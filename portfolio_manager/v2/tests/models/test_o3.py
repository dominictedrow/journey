"""Comprehensive CPU-only tests for Wave 1 Task M13 — Model O3 (CoFinDiff Diffusion + GARCH)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts.calendar import subtract_xnys_sessions
from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError
from src.models.o3 import (
    O3_RAW_INPUT_KEYS,
    O3_UPSTREAM_MODELS,
    OB_FEAT_DIM,
    UPSTREAM_VALUE_DIM,
    GARCHJumpBaseline,
    O3DiffusionModel,
    build_overnight_mask,
    compare_diffusion_vs_garch,
    empirical_crps,
    extract_o3_inputs_at_time,
    extract_order_book_features,
    fit_causal_garch11,
    load_o3_config,
    make_synthetic_o3_dataset,
    score_o3,
    simulate_garch_paths,
    train_real,
    train_smoke,
    write_o3_scores,
)
from src.models.o3.train import main as train_main
from tests.fake_data.loader import load_fake_tables


def _single_sample_from_batch(batch: dict, idx: int = 0) -> tuple[dict, dict]:
    sc = {
        mid: {
            "value": batch["score_inputs"][mid]["value"][idx : idx + 1],
            "missing_flag": batch["score_inputs"][mid]["missing_flag"][idx : idx + 1],
        }
        for mid in O3_UPSTREAM_MODELS
    }
    ac = batch["raw_inputs"]["asset_candles"]
    raw = {
        "asset_candles": {
            "asset_id": ac["asset_id"][idx],
            "asset_type": ac["asset_type"][idx],
            "daily": ac["daily"][idx : idx + 1],
            "intraday": ac["intraday"][idx : idx + 1],
            "anchor_price": ac["anchor_price"][idx : idx + 1],
            "causal_daily_vol": ac["causal_daily_vol"][idx : idx + 1],
            "candles_missing_flag": ac["candles_missing_flag"][idx : idx + 1],
        },
        "recent_order_book": batch["raw_inputs"]["recent_order_book"][idx : idx + 1],
    }
    return sc, raw


def test_parameter_counts_and_cpu_device() -> None:
    full_model = O3DiffusionModel(load_o3_config(tiny=False))
    tiny_model = O3DiffusionModel(load_o3_config(tiny=True))

    assert isinstance(full_model, BaseV2Model)
    assert full_model.model_id == "O3"
    assert full_model.spec.output_names == ("path_p10", "path_p50", "path_p90", "path_vol")
    full_params = full_model.count_parameters()
    tiny_params = tiny_model.count_parameters()
    assert full_params > 200_000
    assert 1_000 < tiny_params < 100_000
    assert next(full_model.denoiser.parameters()).device.type == "cpu"
    assert next(tiny_model.denoiser.parameters()).device.type == "cpu"


def test_exact_wiring_validation_and_output_schema() -> None:
    spec = WIRING_TABLE["O3"]
    assert O3_UPSTREAM_MODELS == ("F1", "O1", "N3", "N4", "P1", "P2", "P3", "P4", "P5", "X1")
    assert set(O3_UPSTREAM_MODELS) == set(spec.upstream_scores)
    assert set(O3_RAW_INPUT_KEYS) == set(spec.raw_inputs)
    assert UPSTREAM_VALUE_DIM == 13

    model = O3DiffusionModel(tiny=True)
    batch = make_synthetic_o3_dataset(n_samples=2, equity_frac=0.5, seed=7)
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 11)

    # Equity (idx 0): 100 paths x 130 steps
    sc_eq, raw_eq = _single_sample_from_batch(batch, 0)
    paths_eq, df_eq = model.predict_paths_and_scores(
        run_time=rt,
        score_inputs=sc_eq,
        raw_inputs=raw_eq,
        fold_id="wf_o3_test",
        trained_through=tt,
        n_paths=100,
        ddim_steps=10,
        seed=123,
    )
    assert paths_eq.shape == (100, 130)
    assert paths_eq.dtype == np.float64
    assert np.all(np.isfinite(paths_eq)) and np.all(paths_eq > 0.0)

    assert list(df_eq.columns) == list(SCORES_COLUMNS)
    assert len(df_eq) == 4
    assert list(df_eq["output_name"]) == ["path_p10", "path_p50", "path_p90", "path_vol"]
    assert (df_eq["model_id"] == "O3").all()
    assert (df_eq["missing_flag"] == 0).all()
    assert df_eq["value"].dtype == np.float64
    assert df_eq["missing_flag"].dtype == np.int8
    validate_scores(df_eq, enforce_oof_gap=True, allow_live=False)

    vals = dict(zip(df_eq["output_name"], df_eq["value"]))
    assert vals["path_p10"] <= vals["path_p50"] <= vals["path_p90"]
    assert vals["path_vol"] >= 0.0

    # Crypto (idx 1): 100 paths x 168 steps
    sc_cr, raw_cr = _single_sample_from_batch(batch, 1)
    paths_cr = model.sample_paths(
        score_inputs=sc_cr,
        raw_inputs=raw_cr,
        run_time=rt,
        n_paths=100,
        ddim_steps=10,
        seed=123,
    )
    assert paths_cr.shape == (100, 168)
    assert np.all(np.isfinite(paths_cr)) and np.all(paths_cr > 0.0)

    # Reject unlisted upstream score (N1)
    bad_scores = {**sc_eq, "N1": {"value": np.zeros((1, 1)), "missing_flag": np.zeros((1, 1))}}
    with pytest.raises(ValueError, match="Wiring violation"):
        model.predict(run_time=rt, score_inputs=bad_scores, raw_inputs=raw_eq, fold_id="wf_1", trained_through=tt)

    # Reject unlisted upstream score (X2)
    bad_scores_2 = {**sc_eq, "X2": {"value": np.zeros((1, 1)), "missing_flag": np.zeros((1, 1))}}
    with pytest.raises(ValueError, match="unexpected upstream score"):
        model.sample_paths(score_inputs=bad_scores_2, raw_inputs=raw_eq)

    # Reject unlisted raw input
    bad_raw = {**raw_eq, "articles_since_last_run": pd.DataFrame()}
    with pytest.raises(ValueError, match="unexpected raw input"):
        model.predict(run_time=rt, score_inputs=sc_eq, raw_inputs=bad_raw, fold_id="wf_1", trained_through=tt)

    # Reject missing required upstream key
    incomplete_scores = {k: v for k, v in sc_eq.items() if k != "X1"}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs=incomplete_scores, raw_inputs=raw_eq, fold_id="wf_1", trained_through=tt)


def test_memorizes_32_fake_trajectories() -> None:
    cfg = load_o3_config(tiny=True)
    cfg["diffusion"]["cfg_drop_prob"] = 0.0

    batch = make_synthetic_o3_dataset(n_samples=32, config=cfg, seed=101, equity_frac=0.5)
    # Confirm equity overnight jumps are populated strictly on session boundaries (k % 13 == 0)
    ov = build_overnight_mask(130, "equity", bars_per_session=13)
    assert int(ov.sum()) == 10
    assert np.all(batch["loss_mask"][0, 1, :130] == ov)
    assert np.all(batch["loss_mask"][0, 0, :130] == (1.0 - ov))
    assert np.all(batch["loss_mask"][-1, 1, :] == 0.0)
    assert np.all(batch["loss_mask"][-1, 0, :168] == 1.0)

    model = O3DiffusionModel(config=cfg)
    metrics = model.fit_smoke(batch)
    assert metrics["n_samples"] == 32.0
    assert np.isfinite(metrics["initial_loss"])
    assert np.isfinite(metrics["final_loss"])
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.50, (
        f"Expected sharp denoising MSE drop (>50%), got initial={metrics['initial_loss']:.4f}, "
        f"final={metrics['final_loss']:.4f}, reduction={metrics['mse_reduction_frac']:.3f}"
    )


def test_missing_values_skipped_branches_and_dual_ob_modes() -> None:
    model = O3DiffusionModel(tiny=True)
    batch = make_synthetic_o3_dataset(n_samples=2, equity_frac=0.5, seed=9)
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 11)

    # 1. All 10 upstream branches skipped (None)
    skipped_scores = {mid: None for mid in O3_UPSTREAM_MODELS}
    _, raw_eq = _single_sample_from_batch(batch, 0)
    paths_skip = model.sample_paths(score_inputs=skipped_scores, raw_inputs=raw_eq, n_paths=20, ddim_steps=5, seed=1)
    assert paths_skip.shape == (20, 130)
    assert np.all(np.isfinite(paths_skip)) and np.all(paths_skip > 0.0)

    # 2. Upstream values with NaN / Inf + missing_flag=1
    nan_scores = {
        mid: {
            "value": np.full((1, len(WIRING_TABLE[mid].output_names)), np.nan, dtype=np.float32),
            "missing_flag": np.ones((1, len(WIRING_TABLE[mid].output_names)), dtype=np.float32),
        }
        for mid in O3_UPSTREAM_MODELS
    }
    raw_nan = {
        "asset_candles": {
            "asset_id": "SPY",
            "asset_type": "equity",
            "daily": np.full((1, 60, 6), np.nan, dtype=np.float32),
            "intraday": np.full((1, 64, 3), np.inf, dtype=np.float32),
            "anchor_price": np.asarray([np.nan], dtype=np.float32),
            "causal_daily_vol": np.asarray([np.nan], dtype=np.float32),
            "candles_missing_flag": np.asarray([1.0], dtype=np.float32),
        },
        "recent_order_book": None,
    }
    df_miss = model.predict(run_time=rt, score_inputs=nan_scores, raw_inputs=raw_nan, fold_id="wf_miss", trained_through=tt)
    validate_scores(df_miss, enforce_oof_gap=True, allow_live=False)
    assert (df_miss["missing_flag"] == 1).all()
    assert np.all(np.isfinite(df_miss["value"].to_numpy(dtype=np.float64)))

    # 3. Verify L1 stock vs L2 crypto order book mode encoding
    tables = load_fake_tables()
    ob_df = tables["order_book"]
    l1_vec, l1_mid = extract_order_book_features(ob_df, asset_id="SPY", run_time=rt)
    l2_vec, l2_mid = extract_order_book_features(ob_df, asset_id="BTC/USD", run_time=rt)
    assert l1_vec.shape == (OB_FEAT_DIM,) and l2_vec.shape == (OB_FEAT_DIM,)
    assert l1_mid is not None and l1_mid > 0.0
    assert l2_mid is not None and l2_mid > 0.0
    assert l1_vec[10] == 1.0 and l1_vec[11] == 0.0 and l1_vec[12] == 0.0  # L1 top-of-book
    assert l2_vec[10] == 0.0 and l2_vec[11] == 0.0 and l2_vec[12] == 1.0  # L2 full depth

    # 4. Completely missing asset_candles=None returns unit-anchored finite positive paths
    paths_none = model.sample_paths(
        score_inputs=skipped_scores,
        raw_inputs={"asset_candles": None, "recent_order_book": None},
        asset_type="crypto",
        n_paths=16,
        ddim_steps=5,
        seed=3,
    )
    assert paths_none.shape == (16, 168)
    assert np.all(np.isfinite(paths_none)) and np.all(paths_none > 0.0)


def test_save_and_reload_identical_outputs(tmp_path: Path) -> None:
    cfg = load_o3_config(tiny=True)
    cfg["smoke_training"]["max_epochs"] = 10
    batch = make_synthetic_o3_dataset(n_samples=8, config=cfg, seed=55)
    model = O3DiffusionModel(config=cfg)
    model.fit_smoke(batch)

    sc_eq, raw_eq = _single_sample_from_batch(batch, 0)
    sc_cr, raw_cr = _single_sample_from_batch(batch, 7)
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 11)

    paths_eq_before, df_before = model.predict_paths_and_scores(
        run_time=rt, score_inputs=sc_eq, raw_inputs=raw_eq, fold_id="wf_sr", trained_through=tt, n_paths=32, seed=77
    )
    paths_cr_before = model.sample_paths(score_inputs=sc_cr, raw_inputs=raw_cr, n_paths=32, seed=88)

    # Directory format save/load
    save_dir = tmp_path / "o3_dir"
    model.save(save_dir)
    reloaded = O3DiffusionModel.load(save_dir)
    paths_eq_after, df_after = reloaded.predict_paths_and_scores(
        run_time=rt, score_inputs=sc_eq, raw_inputs=raw_eq, fold_id="wf_sr", trained_through=tt, n_paths=32, seed=77
    )
    paths_cr_after = reloaded.sample_paths(score_inputs=sc_cr, raw_inputs=raw_cr, n_paths=32, seed=88)

    assert np.allclose(paths_eq_before, paths_eq_after, atol=1e-6, rtol=1e-6)
    assert np.allclose(paths_cr_before, paths_cr_after, atol=1e-6, rtol=1e-6)
    assert np.allclose(df_before["value"].to_numpy(), df_after["value"].to_numpy(), atol=1e-6, rtol=1e-6)

    # Single .pt file format save/load
    save_pt = tmp_path / "o3.pt"
    model.save(save_pt)
    reloaded_pt = O3DiffusionModel.load(save_pt)
    paths_pt = reloaded_pt.sample_paths(score_inputs=sc_cr, raw_inputs=raw_cr, n_paths=32, seed=88)
    assert np.allclose(paths_cr_before, paths_pt, atol=1e-6, rtol=1e-6)


def test_training_lock_enforced(tmp_path: Path) -> None:
    model = O3DiffusionModel(tiny=True)
    batch = make_synthetic_o3_dataset(n_samples=4, seed=1)

    with pytest.raises(DataGateLockedError):
        model.fit(batch, gate_path=tmp_path / "nonexistent_gate.json", device="cpu")

    with pytest.raises(DataGateLockedError):
        train_real(gate_path=tmp_path / "nonexistent_gate.json")

    with pytest.raises(DataGateLockedError):
        train_main([])

    with pytest.raises(DataGateLockedError):
        model._fit_impl(batch, device="cuda", smoke=False)


def test_fake_data_pit_no_lookahead_and_smoke_scoring(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    ob_df = tables["order_book"]
    scores_df = tables["scores"]

    cfg = load_o3_config(tiny=True)
    cfg["smoke_training"]["max_epochs"] = 12
    rt = sorted(pd.DatetimeIndex(scores_df["run_time"].unique()))[-1]
    tt = subtract_xnys_sessions(rt, 12)

    # Strict PIT check: appending wildly extreme future rows after rt MUST NOT alter extracted features
    sc_base, raw_base = extract_o3_inputs_at_time(
        run_time=rt, asset_id="SPY", series=series_df, order_book=ob_df, scores=scores_df, config=cfg
    )
    future_series = pd.concat(
        [
            series_df,
            pd.DataFrame(
                [
                    {
                        "asset_id": "SPY",
                        "event_time": rt + pd.Timedelta(minutes=1),
                        "known_time": rt + pd.Timedelta(minutes=2),
                        "field": "close_30m",
                        "value": 999999.0,
                        "source": "future_leak_probe",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    future_ob = pd.concat(
        [
            ob_df,
            pd.DataFrame(
                [
                    {
                        "asset_id": "SPY",
                        "time": rt + pd.Timedelta(minutes=1),
                        "side": "bid",
                        "level": 0,
                        "price": 999999.0,
                        "size": 1e9,
                        "source": "future_leak_probe",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    sc_fut, raw_fut = extract_o3_inputs_at_time(
        run_time=rt, asset_id="SPY", series=future_series, order_book=future_ob, scores=scores_df, config=cfg
    )
    assert np.allclose(raw_base["asset_candles"]["intraday"], raw_fut["asset_candles"]["intraday"], atol=0.0)
    assert np.allclose(raw_base["asset_candles"]["anchor_price"], raw_fut["asset_candles"]["anchor_price"], atol=0.0)
    assert np.allclose(raw_base["recent_order_book"], raw_fut["recent_order_book"], atol=0.0)
    assert set(sc_base.keys()) == set(sc_fut.keys())

    # Full smoke train + score + parquet write roundtrip
    model, metrics = train_smoke(out_dir=tmp_path / "o3_smoke", n_samples=16, use_tiny=True)
    assert metrics["n_samples"] == 16.0
    assert (tmp_path / "o3_smoke" / "weights.pt").is_file()

    # Reject OOF scoring without purge gap
    with pytest.raises(ContractViolationError):
        score_o3(
            model,
            series_df=series_df,
            order_book_df=ob_df,
            scores_df=scores_df,
            asset_ids=["SPY"],
            run_times=[rt],
            fold_id="wf_bad",
            trained_through=rt,
            n_paths=16,
            ddim_steps=5,
        )

    out_scores, paths_map = score_o3(
        model,
        series_df=series_df,
        order_book_df=ob_df,
        scores_df=scores_df,
        asset_ids=["SPY", "BTC/USD"],
        run_times=[rt],
        fold_id="wf_smoke",
        trained_through=tt,
        n_paths=25,
        ddim_steps=5,
        return_paths=True,
    )
    assert len(out_scores) == 8
    assert paths_map[("SPY", rt)].shape == (25, 130)
    assert paths_map[("BTC/USD", rt)].shape == (25, 168)

    pq_path = write_o3_scores(out_scores, tmp_path / "o3_scores.parquet", allow_live=False)
    loaded = read_parquet(pq_path, "scores")
    validate_scores(loaded, enforce_oof_gap=True, allow_live=False)
    assert len(loaded) == 8


def test_garch_baseline_and_diffusion_comparison() -> None:
    # 1. Verify O(M log M) CRPS formula matches brute-force O(M^2) definition
    rng = np.random.default_rng(12)
    ens = rng.normal(0.01, 0.05, size=80)
    y_val = -0.02
    brute = float(np.mean(np.abs(ens - y_val)) - 0.5 * np.mean(np.abs(ens[:, None] - ens[None, :])))
    fast = empirical_crps(ens, y_val)
    assert np.isclose(fast, brute, atol=1e-12, rtol=1e-12)
    assert empirical_crps(np.full(20, 0.05), 0.05) == pytest.approx(0.0, abs=1e-12)

    # 2. Fit real GARCH(1,1) via arch 9.0.0 on synthetic GARCH series & fallback on short series
    sim_rets = np.empty(250, dtype=np.float64)
    h = 0.0002
    for t in range(sim_rets.size):
        eps = np.sqrt(h) * rng.normal()
        sim_rets[t] = eps
        h = 0.00001 + 0.10 * eps * eps + 0.85 * h
    params = fit_causal_garch11(sim_rets, dist="t")
    assert params.used_arch_mle is True
    assert params.alpha + params.beta <= 0.996

    short_params = fit_causal_garch11(np.array([0.01, -0.01, 0.005]), min_obs=30)
    assert short_params.used_arch_mle is False
    assert short_params.last_variance > 0.0

    # 3. Equity jump path check: jump steps match empirical jump bank distribution
    eq_jumps = np.array([0.03, -0.03, 0.04, -0.04, 0.025, -0.025], dtype=np.float64)
    eq_paths = simulate_garch_paths(
        params,
        anchor_price=100.0,
        horizon_steps=130,
        n_paths=100,
        asset_type="equity",
        overnight_jumps=eq_jumps,
        seed=42,
    )
    assert eq_paths.shape == (100, 130)
    assert np.all(np.isfinite(eq_paths)) and np.all(eq_paths > 0.0)
    first_step_ret = np.log(eq_paths[:, 0] / 100.0)
    assert np.all(np.isin(np.round(first_step_ret, 6), np.round(eq_jumps, 6)))

    # 4. Run GARCHJumpBaseline on fake_data for both SPY (130) & BTC/USD (168) + compare vs Diffusion
    tables = load_fake_tables()
    series_df = tables["series"]
    ob_df = tables["order_book"]
    scores_df = tables["scores"]
    rt = sorted(pd.DatetimeIndex(scores_df["run_time"].unique()))[-1]
    tt = subtract_xnys_sessions(rt, 12)

    cfg = load_o3_config(tiny=True)
    cfg["smoke_training"]["max_epochs"] = 5
    diff_model = O3DiffusionModel(config=cfg)
    baseline = GARCHJumpBaseline(config=cfg)

    diff_list, garch_list, real_list, anchors = [], [], [], []
    for i, aid in enumerate(("SPY", "AAPL", "BTC/USD")):
        sc_in, raw_in = extract_o3_inputs_at_time(
            run_time=rt, asset_id=aid, series=series_df, order_book=ob_df, scores=scores_df, config=cfg
        )
        p0 = float(raw_in["asset_candles"]["anchor_price"][0])
        g_paths, g_params = baseline.sample_from_raw_inputs(raw_in, n_paths=100, seed=42 + i)
        d_paths = diff_model.sample_paths(score_inputs=sc_in, raw_inputs=raw_in, n_paths=100, ddim_steps=5, seed=42 + i)
        expected_h = 168 if aid == "BTC/USD" else 130
        assert g_paths.shape == (100, expected_h)
        assert d_paths.shape == (100, expected_h)
        assert g_params.last_variance > 0.0

        g_scores = baseline.scores_from_paths(g_paths, anchor_price=p0, asset_id=aid, run_time=rt, trained_through=tt)
        validate_scores(g_scores, enforce_oof_gap=True, allow_live=False)

        # Synthetic realized reference path strictly for metric smoke verification
        step_v = float(raw_in["asset_candles"]["causal_daily_vol"][0]) / np.sqrt(12 if aid == "BTC/USD" else 13)
        real_p = p0 * np.exp(np.cumsum(rng.normal(0.0, step_v, size=expected_h)))
        diff_list.append(d_paths)
        garch_list.append(g_paths)
        real_list.append(real_p)
        anchors.append(p0)

    comp = compare_diffusion_vs_garch(
        diffusion_paths=diff_list,
        garch_paths=garch_list,
        realized_paths=real_list,
        anchor_prices=anchors,
    )
    assert isinstance(comp["diffusion_beats_garch_crps"], bool)
    for branch in ("diffusion", "garch"):
        m = comp[branch]
        assert m["crps_terminal"] >= 0.0 and np.isfinite(m["crps_terminal"])
        assert m["wasserstein_terminal"] >= 0.0 and np.isfinite(m["wasserstein_terminal"])
        assert 0.0 <= m["coverage_p10_p90"] <= 1.0
        assert m["vol_ratio"] > 0.0 and np.isfinite(m["vol_ratio"])
