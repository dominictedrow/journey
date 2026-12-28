"""Unit and smoke tests for Wave 1 Task M12: Models O1 (Chart history) & O2 (Order book tracker)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from contracts.calendar import subtract_xnys_sessions
from contracts.validators import validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError
from src.models.o1 import (
    O1_CLASS_NAMES,
    O1_SCORE_SLOTS,
    O1_UPSTREAM_MODELS,
    O1Model,
    extract_o1_candle_array_for_asset,
    load_o1_config,
    make_synthetic_o1_dataset,
    score_o1,
    train_o1,
)
from src.models.o1 import (
    train_smoke as train_smoke_o1,
)
from src.models.o2 import (
    L1_FEAT_DIM,
    L2_FEAT_DIM,
    O2_SCORE_SLOTS,
    O2_UPSTREAM_MODELS,
    O2Model,
    detect_order_book_mode,
    extract_o2_order_book_features_for_asset,
    load_o2_config,
    make_synthetic_o2_dataset,
    score_o2,
    train_o2,
)
from src.models.o2 import (
    train_smoke as train_smoke_o2,
)
from tests.fake_data.loader import load_fake_tables


def test_o1_o2_wiring_table_exact_match() -> None:
    assert O1_UPSTREAM_MODELS == WIRING_TABLE["O1"].upstream_scores
    assert len(O1_UPSTREAM_MODELS) == 11
    assert {m for m, _ in O1_SCORE_SLOTS} == set(WIRING_TABLE["O1"].upstream_scores)
    assert O1_CLASS_NAMES == WIRING_TABLE["O1"].output_names

    assert O2_UPSTREAM_MODELS == WIRING_TABLE["O2"].upstream_scores
    assert len(O2_UPSTREAM_MODELS) == 10
    assert {m for m, _ in O2_SCORE_SLOTS} == set(WIRING_TABLE["O2"].upstream_scores)
    assert WIRING_TABLE["O2"].output_names == ("fill_prob_best", "optimal_limit_price")

    o1 = O1Model(tiny=True)
    o1_batch = make_synthetic_o1_dataset(n_samples=4, seed=1)
    # Reject unlisted upstream score model
    bad_scores_o1 = dict(o1_batch["score_inputs"])
    bad_scores_o1["N1"] = {"value": np.zeros(4), "missing_flag": np.zeros(4)}
    with pytest.raises(ValueError, match="Wiring violation for O1"):
        o1.predict_proba(score_inputs=bad_scores_o1, raw_inputs=o1_batch["raw_inputs"])

    # Reject unlisted raw input
    bad_raw_o1 = dict(o1_batch["raw_inputs"])
    bad_raw_o1["recent_order_book"] = {}
    with pytest.raises(ValueError, match="Wiring violation for O1"):
        o1.predict_proba(score_inputs=o1_batch["score_inputs"], raw_inputs=bad_raw_o1)

    o2 = O2Model(tiny=True)
    o2_batch = make_synthetic_o2_dataset(n_samples=4, seed=2)
    # Reject unlisted upstream score model
    bad_scores_o2 = dict(o2_batch["score_inputs"])
    bad_scores_o2["X2"] = {"value": np.zeros(4), "missing_flag": np.zeros(4)}
    with pytest.raises(ValueError, match="Wiring violation for O2"):
        o2.predict_curve(score_inputs=bad_scores_o2, raw_inputs=o2_batch["raw_inputs"])

    # Reject unlisted raw input
    bad_raw_o2 = dict(o2_batch["raw_inputs"])
    bad_raw_o2["asset_candles"] = {}
    with pytest.raises(ValueError, match="Wiring violation for O2"):
        o2.predict_curve(score_inputs=o2_batch["score_inputs"], raw_inputs=bad_raw_o2)


def test_o1_full_kronos_small_parameter_count_meta() -> None:
    cfg_full = load_o1_config(tiny=False)
    assert int(cfg_full["active_architecture"]["max_seq_len"]) == 512
    with torch.device("meta"):
        full_model = O1Model(config=cfg_full)
    n_params = full_model.n_parameters
    assert 24_000_000 <= n_params <= 25_500_000, f"Expected ~24.7M Kronos-small params, got {n_params:,}"

    tiny_model = O1Model(tiny=True)
    assert tiny_model.n_parameters < 200_000


def test_o1_memorizes_32_fake_examples_and_calibrates() -> None:
    cfg = load_o1_config(tiny=True)
    batch = make_synthetic_o1_dataset(n_samples=32, seed=42, config=cfg)
    model = O1Model(config=cfg, tiny=True)
    metrics = model.fit_smoke(batch)

    assert np.isfinite(metrics["initial_loss"]) and np.isfinite(metrics["final_loss"])
    assert metrics["final_loss"] < 0.25 * metrics["initial_loss"], f"O1 CE failed to drop: {metrics}"
    assert metrics["train_accuracy"] >= 0.95, f"O1 accuracy too low: {metrics}"

    temp = model.calibrate_temperature(batch, device="cpu")
    assert temp > 0.0 and np.isfinite(temp)

    probs, ids = model.predict_proba(
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
    )
    assert probs.shape == (32, 3)
    assert len(ids) == 32
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)


def test_o1_missing_values_skipped_branches_and_save_reload(tmp_path: Path) -> None:
    cfg = load_o1_config(tiny=True)
    batch = make_synthetic_o1_dataset(n_samples=8, seed=7, config=cfg)
    model = O1Model(config=cfg, tiny=True)
    model.fit_smoke(batch)

    # All upstream branches skipped / None / NaN / Inf + completely empty candles
    skipped_scores = {
        mid: {
            "value": np.full((8, batch["score_inputs"][mid]["value"].shape[1]), np.nan, dtype=np.float32),
            "missing_flag": np.ones((8, batch["score_inputs"][mid]["missing_flag"].shape[1]), dtype=np.float32),
        }
        for mid in O1_UPSTREAM_MODELS
    }
    skipped_scores["X3"] = None
    skipped_scores["N4"]["value"][0, 0] = np.inf

    bad_candles = batch["raw_inputs"]["asset_candles"]["ohlcv"].copy()
    bad_mask = batch["raw_inputs"]["asset_candles"]["valid_mask"].copy()
    bad_candles[0, :, :] = np.nan
    bad_mask[0, :] = 0.0  # completely missing history
    bad_candles[1, -5:, 0] = np.inf
    raw_bad = {
        "asset_candles": {
            "ohlcv": bad_candles,
            "valid_mask": bad_mask,
            "asset_ids": batch["asset_ids"],
        }
    }

    probs_before, _ = model.predict_proba(score_inputs=skipped_scores, raw_inputs=raw_bad)
    assert np.all(np.isfinite(probs_before))
    assert np.all((probs_before >= 0.0) & (probs_before <= 1.0))
    assert np.allclose(probs_before.sum(axis=-1), 1.0, atol=1e-6)

    ckpt_dir = tmp_path / "o1_ckpt"
    model.save(ckpt_dir)
    reloaded = O1Model.load(ckpt_dir)
    probs_after, _ = reloaded.predict_proba(score_inputs=skipped_scores, raw_inputs=raw_bad)
    assert np.allclose(probs_before, probs_after, atol=1e-7, rtol=0.0)

    # Verify missing local pretrained checkpoint fails cleanly without network calls
    with pytest.raises(FileNotFoundError):
        reloaded.load_pretrained_backbone(tmp_path / "does_not_exist.pt")


def test_o1_fake_tables_scoring_and_pit_guard() -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    scores_df = tables["scores"]
    rt = pd.Timestamp(scores_df["run_time"].max())
    tt = subtract_xnys_sessions(rt, WIRING_TABLE["O1"].purge_gap_trading_days + 1)

    model = O1Model(tiny=True, trained_through=tt)
    out = score_o1(
        model=model,
        run_times=[rt],
        asset_ids=["SPY", "BTC/USD"],
        series=series_df,
        scores=scores_df,
        fold_id="wf_smoke_1",
        trained_through=tt,
    )
    validate_scores(out, enforce_oof_gap=True, allow_live=False)
    assert len(out) == 6
    for aid in ("SPY", "BTC/USD"):
        sub = out.loc[out["asset_id"] == aid]
        assert set(sub["output_name"]) == set(O1_CLASS_NAMES)
        assert np.isclose(sub["value"].sum(), 1.0, atol=1e-6)

    # PIT guard: injecting wild future candle must not alter features extracted at rt
    base_arr, base_mask = extract_o1_candle_array_for_asset(
        series_df, asset_id="SPY", run_time=rt, max_seq_len=64
    )
    future_rows = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "event_time": rt + pd.Timedelta(days=1),
                "known_time": rt + pd.Timedelta(days=1, minutes=5),
                "field": f,
                "value": 999999.0,
                "source": "future_inject",
            }
            for f in ("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d")
        ]
    )
    polluted = pd.concat([series_df, future_rows], ignore_index=True)
    poll_arr, poll_mask = extract_o1_candle_array_for_asset(
        polluted, asset_id="SPY", run_time=rt, max_seq_len=64
    )
    assert np.allclose(base_arr, poll_arr, atol=0.0)
    assert np.allclose(base_mask, poll_mask, atol=0.0)


def test_o2_memorizes_32_fake_examples_and_is_strictly_monotone() -> None:
    cfg = load_o2_config(tiny=True)
    batch = make_synthetic_o2_dataset(n_samples=32, seed=42, config=cfg, mix_modes=True)
    model = O2Model(config=cfg, tiny=True)
    metrics = model.fit_smoke(batch)

    assert np.isfinite(metrics["initial_nll"]) and np.isfinite(metrics["final_nll"])
    assert metrics["final_nll"] < 0.45 * metrics["initial_nll"], f"O2 NLL failed to drop: {metrics}"
    assert metrics["final_brier"] < 0.40 * metrics["initial_brier"], f"O2 Brier failed to drop: {metrics}"

    res = model.predict_curve(
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
    )
    fill_probs = res["fill_probs"]  # [B, M, K]
    assert fill_probs.shape == (
        32,
        len(cfg["survival"]["offset_grid_bps"]),
        len(cfg["survival"]["time_bucket_edges_sec"]),
    )
    assert np.all(np.isfinite(fill_probs))
    assert np.all((fill_probs >= 0.0) & (fill_probs <= 1.0))

    # Strict monotonicity vs price aggressiveness (more aggressive -> >= fill prob)
    assert np.all(np.diff(fill_probs, axis=1) <= 1e-7), "Fill probability must be non-increasing in passive offset"
    # Strict monotonicity vs wait time (longer horizon -> >= fill prob)
    assert np.all(np.diff(fill_probs, axis=2) >= -1e-7), "Fill probability must be non-decreasing in time bucket"

    assert np.all((res["fill_prob_best"] >= 0.0) & (res["fill_prob_best"] <= 1.0))
    assert np.all(np.isfinite(res["optimal_limit_price"]) & (res["optimal_limit_price"] > 0.0))

    # Verify buy vs sell limit direction around mid
    buy_res = model.predict_curve(
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
        sides=["buy"] * 32,
    )
    sell_res = model.predict_curve(
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
        sides=["sell"] * 32,
    )
    mids = batch["raw_inputs"]["recent_order_book"]["mid_prices"]
    best_off_buy = buy_res["offset_grid_bps"][buy_res["best_offset_idx"]]
    best_off_sell = sell_res["offset_grid_bps"][sell_res["best_offset_idx"]]
    assert np.allclose(buy_res["optimal_limit_price"], np.maximum(mids * (1.0 - best_off_buy * 1e-4), 1e-6), rtol=1e-5)
    assert np.allclose(sell_res["optimal_limit_price"], np.maximum(mids * (1.0 + best_off_sell * 1e-4), 1e-6), rtol=1e-5)


def test_o2_dual_modes_missing_branches_and_save_reload(tmp_path: Path) -> None:
    tables = load_fake_tables()
    ob_df = tables["order_book"]
    scores_df = tables["scores"]
    rt = pd.Timestamp(ob_df["time"].max())
    tt = subtract_xnys_sessions(rt, WIRING_TABLE["O2"].purge_gap_trading_days + 1)

    btc_ob = ob_df.loc[ob_df["asset_id"] == "BTC/USD"]
    spy_ob = ob_df.loc[ob_df["asset_id"] == "SPY"]
    assert detect_order_book_mode(btc_ob) == "full_depth"
    assert detect_order_book_mode(spy_ob) == "top_of_book"
    assert detect_order_book_mode(ob_df.iloc[0:0]) == "missing"

    btc_l2 = extract_o2_order_book_features_for_asset(ob_df, asset_id="BTC/USD", run_time=rt, mode="auto")
    assert btc_l2["is_full_depth"] == 1.0 and btc_l2["ob_missing_flag"] == 0.0
    assert btc_l2["l2_features"].shape == (L2_FEAT_DIM,)
    assert btc_l2["l1_features"].shape == (L1_FEAT_DIM,)

    # Forced top_of_book on L2 book must match features after dropping level >= 1
    btc_forced_l1 = extract_o2_order_book_features_for_asset(
        ob_df, asset_id="BTC/USD", run_time=rt, mode="top_of_book"
    )
    btc_only_l0 = extract_o2_order_book_features_for_asset(
        ob_df.loc[ob_df["level"] == 0], asset_id="BTC/USD", run_time=rt, mode="auto"
    )
    assert btc_forced_l1["is_full_depth"] == 0.0
    assert np.allclose(btc_forced_l1["l1_features"], btc_only_l0["l1_features"], atol=1e-7)

    # PIT guard: future order book snapshot must not alter extracted features
    fut_ob = pd.DataFrame(
        [
            {
                "asset_id": "BTC/USD",
                "time": rt + pd.Timedelta(minutes=5),
                "side": "bid",
                "level": 0,
                "price": 999999.0,
                "size": 500.0,
                "source": "future_inject",
            },
            {
                "asset_id": "BTC/USD",
                "time": rt + pd.Timedelta(minutes=5),
                "side": "ask",
                "level": 0,
                "price": 1000001.0,
                "size": 500.0,
                "source": "future_inject",
            },
        ]
    )
    btc_poll = extract_o2_order_book_features_for_asset(
        pd.concat([ob_df, fut_ob], ignore_index=True), asset_id="BTC/USD", run_time=rt, mode="auto"
    )
    assert np.allclose(btc_l2["l2_features"], btc_poll["l2_features"], atol=0.0)

    # Train tiny smoke model, score BOTH BTC/USD (full_depth) + SPY (top_of_book) + MISSING_ASSET
    synth = make_synthetic_o2_dataset(n_samples=32, seed=9, mix_modes=True)
    model = O2Model(tiny=True, trained_through=tt)
    model.fit_smoke(synth)

    out_df = score_o2(
        model=model,
        run_times=[rt],
        asset_ids=["BTC/USD", "SPY", "MISSING_ASSET"],
        order_book=ob_df,
        scores=scores_df,
        fold_id="wf_smoke_1",
        trained_through=tt,
    )
    validate_scores(out_df, enforce_oof_gap=True, allow_live=False)
    assert len(out_df) == 6
    assert (out_df.loc[out_df["asset_id"] == "BTC/USD", "missing_flag"] == 0).all()
    assert (out_df.loc[out_df["asset_id"] == "SPY", "missing_flag"] == 0).all()
    assert (out_df.loc[out_df["asset_id"] == "MISSING_ASSET", "missing_flag"] == 1).all()
    fp_rows = out_df.loc[out_df["output_name"] == "fill_prob_best", "value"].to_numpy()
    px_rows = out_df.loc[out_df["output_name"] == "optimal_limit_price", "value"].to_numpy()
    assert np.all(np.isfinite(fp_rows) & (fp_rows >= 0.0) & (fp_rows <= 1.0))
    assert np.all(np.isfinite(px_rows) & (px_rows > 0.0))

    # All upstream skipped + NaN/Inf features + save/reload exact match
    skipped_scores = {
        mid: {
            "value": np.full((8, synth["score_inputs"][mid]["value"].shape[1]), np.nan, dtype=np.float32),
            "missing_flag": np.ones((8, synth["score_inputs"][mid]["missing_flag"].shape[1]), dtype=np.float32),
        }
        for mid in O2_UPSTREAM_MODELS
    }
    skipped_scores["O1"] = None
    l2_bad = synth["raw_inputs"]["recent_order_book"]["l2_features"][:8].copy()
    l1_bad = synth["raw_inputs"]["recent_order_book"]["l1_features"][:8].copy()
    l2_bad[0, 0] = np.nan
    l1_bad[1, 1] = np.inf
    raw_bad = {
        "recent_order_book": {
            "l2_features": l2_bad,
            "l1_features": l1_bad,
            "is_full_depth": synth["raw_inputs"]["recent_order_book"]["is_full_depth"][:8],
            "ob_missing_flag": np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32),
            "mid_prices": synth["raw_inputs"]["recent_order_book"]["mid_prices"][:8],
            "half_spread_bps": synth["raw_inputs"]["recent_order_book"]["half_spread_bps"][:8],
            "sides": synth["raw_inputs"]["recent_order_book"]["sides"][:8],
            "asset_ids": synth["asset_ids"][:8],
        }
    }
    res_before = model.predict_curve(score_inputs=skipped_scores, raw_inputs=raw_bad)
    ckpt_dir = tmp_path / "o2_ckpt"
    model.save(ckpt_dir)
    reloaded = O2Model.load(ckpt_dir)
    res_after = reloaded.predict_curve(score_inputs=skipped_scores, raw_inputs=raw_bad)
    assert np.allclose(res_before["survival"], res_after["survival"], atol=1e-7, rtol=0.0)
    assert np.allclose(res_before["fill_probs"], res_after["fill_probs"], atol=1e-7, rtol=0.0)
    assert np.allclose(
        res_before["optimal_limit_price"], res_after["optimal_limit_price"], atol=1e-7, rtol=0.0
    )


def test_training_lock_enforced_and_smoke_cli_helpers(tmp_path: Path) -> None:
    missing_gate = tmp_path / "unsigned_gate.json"
    with pytest.raises(DataGateLockedError):
        train_o1(gate_path=missing_gate)
    with pytest.raises(DataGateLockedError):
        train_o2(gate_path=missing_gate)

    o1 = O1Model(tiny=True)
    with pytest.raises(DataGateLockedError):
        o1.fit(make_synthetic_o1_dataset(n_samples=4), gate_path=missing_gate)

    o2 = O2Model(tiny=True)
    with pytest.raises(DataGateLockedError):
        o2.fit(make_synthetic_o2_dataset(n_samples=4), gate_path=missing_gate)

    res1 = train_smoke_o1(n_samples=16, tiny=True, out_dir=tmp_path / "smoke_o1", use_fake_tables=True)
    assert res1["device"] == "cpu" and Path(res1["checkpoint"]).is_dir()

    res2 = train_smoke_o2(n_samples=16, tiny=True, out_dir=tmp_path / "smoke_o2")
    assert res2["device"] == "cpu" and Path(res2["checkpoint"]).is_dir()
