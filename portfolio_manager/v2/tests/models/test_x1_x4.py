"""Tests for Wave 1 Task M8: Model X1 (Crypto risk score) and Model X4 (GDP projection)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from contracts.calendar import subtract_xnys_sessions
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import FULL_MACRO_SET_RAW, WIRING_TABLE
from src.lock import DataGateLockedError
from src.models.x1 import (
    X1_FEATURE_NAMES,
    X1CryptoRiskModel,
    build_x1_dataset_from_tables,
    extract_x1_raw_inputs_from_series,
    load_x1_config,
    raw_inputs_to_x1_features,
    score_x1,
    write_x1_scores,
)
from src.models.x1 import train_real as x1_train_real
from src.models.x1 import train_smoke as x1_train_smoke
from src.models.x1.dataset import build_btc_20d_scaled_labels
from src.models.x1.model import _instantiate_tabpfn_regressor
from src.models.x1.train import main as x1_main
from src.models.x4 import (
    X4_ECONOMIES,
    X4_X3_OUTPUTS,
    X4GDPProjectionModel,
    build_x4_dataset_from_tables,
    extract_x4_inputs_from_tables,
    inputs_to_x4_tensors,
    load_x4_config,
    score_x4,
    write_x4_scores,
)
from src.models.x4 import train_real as x4_train_real
from src.models.x4 import train_smoke as x4_train_smoke
from src.models.x4.dataset import build_gdp_target_labels
from src.models.x4.train import main as x4_main
from tests.fake_data.loader import load_fake_tables


def _make_x3_df(
    run_time: pd.Timestamp,
    values: tuple[float, float, float, float] = (0.2, -0.1, 0.5, 0.3),
    missing_flag: int = 0,
    fold_id: str = "wf_fake_1",
) -> pd.DataFrame:
    tt = subtract_xnys_sessions(run_time, 11)
    rows = [
        {
            "run_time": run_time,
            "model_id": "X3",
            "output_name": name,
            "asset_id": "SPY",
            "value": float(val),
            "missing_flag": np.int8(missing_flag),
            "fold_id": fold_id,
            "trained_through": tt,
        }
        for name, val in zip(X4_X3_OUTPUTS, values)
    ]
    df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
    df["value"] = df["value"].astype("float64")
    df["missing_flag"] = df["missing_flag"].astype("int8")
    return coerce_utc_timestamps(df, ("run_time", "trained_through"))


# ---------------------------------------------------------------------------
# Model X1 tests
# ---------------------------------------------------------------------------


def test_x1_wiring_schema_and_20d_purge_gap() -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    cfg = load_x1_config(tiny=True)
    cfg["backend"] = "context_attn"
    model, _ = x1_train_smoke(n_samples=32, use_tiny=True)

    spec = WIRING_TABLE["X1"]
    assert spec.upstream_scores == ()
    assert spec.purge_gap_trading_days == 20
    assert len(spec.raw_inputs) == 9
    assert len(X1_FEATURE_NAMES) == 44

    rt = pd.Timestamp(series_df["event_time"].max()).tz_convert("UTC")
    raw_in = extract_x1_raw_inputs_from_series(series_df, rt, cfg)
    assert set(raw_in.keys()) == set(spec.raw_inputs)

    # Exact output schema (live)
    out = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw_in, fold_id="live")
    assert list(out.columns) == list(SCORES_COLUMNS)
    assert len(out) == 1
    assert out.iloc[0]["model_id"] == "X1"
    assert out.iloc[0]["output_name"] == "crypto_macro_risk"
    assert out.iloc[0]["asset_id"] == "BTC/USD"
    assert out["value"].dtype == np.float64
    assert out["missing_flag"].dtype == np.int8
    assert int(out.iloc[0]["missing_flag"]) == 0
    assert np.isfinite(out["value"].to_numpy()).all()

    # Reject unexpected upstream score
    with pytest.raises(ValueError, match="unexpected upstream score"):
        model.predict(run_time=rt, score_inputs={"P1": pd.DataFrame()}, raw_inputs=raw_in)

    # Reject unlisted raw input
    bad_raw = dict(raw_in)
    bad_raw["unexpected_key"] = None
    with pytest.raises(ValueError, match="unexpected raw input"):
        model.predict(run_time=rt, score_inputs={}, raw_inputs=bad_raw)

    # Reject missing required raw input
    short_raw = {k: v for k, v in raw_in.items() if k != "move_index"}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs={}, raw_inputs=short_raw)

    # Reject naive timestamp
    with pytest.raises(ContractViolationError, match="timezone-aware UTC"):
        model.predict(run_time=pd.Timestamp("2025-06-30"), score_inputs={}, raw_inputs=raw_in)

    # Enforce 20-trading-day XNYS purge gap on non-live fold (15 sessions must FAIL)
    tt_too_close = subtract_xnys_sessions(rt, 15)
    with pytest.raises(ContractViolationError, match="purge gap violation"):
        model.predict(
            run_time=rt,
            score_inputs={},
            raw_inputs=raw_in,
            fold_id="wf_2025",
            trained_through=tt_too_close,
        )

    # >= 20 strict XNYS sessions must PASS (subtract_xnys_sessions(rt, 21) guarantees >=20 strict)
    tt_ok = subtract_xnys_sessions(rt, 21)
    out_oof = model.predict(
        run_time=rt,
        score_inputs={},
        raw_inputs=raw_in,
        fold_id="wf_2025",
        trained_through=tt_ok,
    )
    validate_scores(out_oof, enforce_oof_gap=True, allow_live=False)


def test_x1_memorizes_32_fake_examples_and_learns_gradients() -> None:
    model, metrics = x1_train_smoke(n_samples=32, use_tiny=True)
    assert metrics["n_samples"] == 32.0
    assert metrics["final_mse"] < metrics["init_mse"] * 0.15
    assert metrics["train_r2"] > 0.85
    assert metrics["final_loo_mse"] < metrics["init_loo_mse"]
    assert next(model.net.parameters()).device.type == "cpu"

    # Confirm gradient flows through every key sub-module
    model.net.train()
    model.net.zero_grad()
    pred = model.net(model.net.ctx_x, model.net.ctx_m, mask_self=True)
    loss = torch.nn.functional.mse_loss(pred, model.net.ctx_y)
    loss.backward()
    for name in ("feature_enc", "y_enc", "q_proj", "k_proj", "v_proj", "head"):
        mod = getattr(model.net, name)
        grad_norm = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert grad_norm > 0.0, f"Zero gradient in X1 {name}"


def test_x1_missing_values_and_skipped_branches() -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    cfg = load_x1_config(tiny=True)
    cfg["backend"] = "context_attn"
    model, _ = x1_train_smoke(n_samples=32, use_tiny=True)
    rt = pd.Timestamp(series_df["event_time"].max()).tz_convert("UTC")
    raw_in = extract_x1_raw_inputs_from_series(series_df, rt, cfg)

    # Scattered NaN / Inf values
    noisy = {k: v.copy() for k, v in raw_in.items()}
    for k in ("dollar_value", "move_index", "crypto_performance"):
        df = noisy[k]
        if not df.empty:
            df.iloc[0, df.columns.get_loc("value")] = np.nan
            if len(df) > 1:
                df.iloc[1, df.columns.get_loc("value")] = np.inf
    out_noisy = model.predict(run_time=rt, score_inputs={}, raw_inputs=noisy, fold_id="live")
    assert np.isfinite(out_noisy["value"].to_numpy()).all()
    assert int(out_noisy.iloc[0]["missing_flag"]) == 0

    # Partial skipped branches
    partial = {k: (None if k in ("etf_positioning", "commodity_changes", "unemployment") else v) for k, v in raw_in.items()}
    out_partial = model.predict(run_time=rt, score_inputs={}, raw_inputs=partial, fold_id="live")
    assert np.isfinite(out_partial["value"].to_numpy()).all()
    assert int(out_partial.iloc[0]["missing_flag"]) == 0

    # All-None inputs -> finite value and missing_flag=1
    all_none = {k: None for k in WIRING_TABLE["X1"].raw_inputs}
    out_none = model.predict(run_time=rt, score_inputs={}, raw_inputs=all_none, fold_id="live")
    assert np.isfinite(out_none["value"].to_numpy()).all()
    assert int(out_none.iloc[0]["missing_flag"]) == 1

    # All-empty DataFrames -> finite value and missing_flag=1
    all_empty = {k: v.iloc[0:0].copy() for k, v in raw_in.items()}
    out_empty = model.predict(run_time=rt, score_inputs={}, raw_inputs=all_empty, fold_id="live")
    assert np.isfinite(out_empty["value"].to_numpy()).all()
    assert int(out_empty.iloc[0]["missing_flag"]) == 1


def test_x1_save_reload_identical_outputs(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    cfg = load_x1_config(tiny=True)
    cfg["backend"] = "context_attn"
    model, _ = x1_train_smoke(n_samples=32, use_tiny=True)
    rt = pd.Timestamp(series_df["event_time"].max()).tz_convert("UTC")
    raw_in = extract_x1_raw_inputs_from_series(series_df, rt, cfg)

    ckpt_dir = tmp_path / "x1_ckpt"
    model.save(ckpt_dir)
    reloaded = X1CryptoRiskModel.load(ckpt_dir, device="cpu")

    p1 = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw_in, fold_id="live")
    p2 = reloaded.predict(run_time=rt, score_inputs={}, raw_inputs=raw_in, fold_id="live")
    assert np.allclose(p1["value"].to_numpy(), p2["value"].to_numpy(), atol=1e-7, rtol=0.0)

    all_none = {k: None for k in WIRING_TABLE["X1"].raw_inputs}
    n1 = model.predict(run_time=rt, score_inputs={}, raw_inputs=all_none, fold_id="live")
    n2 = reloaded.predict(run_time=rt, score_inputs={}, raw_inputs=all_none, fold_id="live")
    assert np.allclose(n1["value"].to_numpy(), n2["value"].to_numpy(), atol=1e-7, rtol=0.0)


def test_x1_point_in_time_no_lookahead_and_first_published() -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    cfg = load_x1_config(tiny=True)
    dates = sorted(series_df.loc[series_df["field"] == "close_1d", "event_time"].unique())
    rt = pd.Timestamp(dates[-25]).tz_convert("UTC")

    raw_clean = extract_x1_raw_inputs_from_series(series_df, rt, cfg)
    x_clean, m_clean, _ = raw_inputs_to_x1_features(raw_clean, rt, cfg)

    # Inject wildly corrupted future rows (known_time > rt) and a post-hoc macro revision
    tampered = series_df.copy()
    future_mask = tampered["known_time"] > rt
    tampered.loc[future_mask, "value"] = tampered.loc[future_mask, "value"] + 1e6

    liq_past = tampered.loc[(tampered["asset_id"] == "MACRO") & (tampered["field"] == "global_liquidity") & (tampered["known_time"] <= rt)].iloc[-1:].copy()
    liq_past["known_time"] = rt - pd.Timedelta(seconds=5)
    liq_past["value"] = 999999.0
    liq_past["source"] = "z_revised_macro"
    tampered = pd.concat([tampered, liq_past], ignore_index=True)

    raw_tampered = extract_x1_raw_inputs_from_series(tampered, rt, cfg)
    x_tamp, m_tamp, _ = raw_inputs_to_x1_features(raw_tampered, rt, cfg)

    assert np.array_equal(m_clean, m_tamp)
    assert np.allclose(np.nan_to_num(x_clean, nan=-999.0), np.nan_to_num(x_tamp, nan=-999.0), atol=0.0, rtol=0.0)


def test_x1_lock_smoke_cli_and_license_guard(tmp_path: Path) -> None:
    cfg = load_x1_config(tiny=True)
    cfg["backend"] = "context_attn"
    model = X1CryptoRiskModel(config=cfg)
    missing_gate = tmp_path / "no_gate.json"

    # Real-data lock enforcement
    with pytest.raises(DataGateLockedError):
        model.fit({"X": np.zeros((4, 44)), "M": np.zeros((4, 44)), "y": np.zeros(4)}, gate_path=missing_gate)
    with pytest.raises(DataGateLockedError):
        x1_train_real(gate_path=missing_gate)
    with pytest.raises(DataGateLockedError):
        x1_main([])

    # TabPFN non-commercial version guard (prevents accidental v3.5 commercial use)
    noncomm_cfg = load_x1_config(tiny=False)
    noncomm_cfg["tabpfn"]["model_version"] = "v3.5"
    with pytest.raises(PermissionError, match="NON-COMMERCIAL"):
        _instantiate_tabpfn_regressor(noncomm_cfg, device="cpu")

    # Smoke CLI succeeds strictly on CPU
    out_dir = tmp_path / "x1_cli_out"
    metrics = x1_main(["--smoke", "--out-dir", str(out_dir), "--n-samples", "32"])
    assert metrics["train_r2"] > 0.85
    assert (out_dir / "weights.pt").is_file()
    assert (out_dir / "metadata.json").is_file()


def test_x1_score_parquet_roundtrip(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    model, _ = x1_train_smoke(n_samples=32, use_tiny=True)
    dates = sorted(series_df.loc[series_df["field"] == "close_1d", "event_time"].unique())
    run_times = [pd.Timestamp(d).tz_convert("UTC") for d in dates[-3:]]
    tt = subtract_xnys_sessions(run_times[0], 21)

    df = score_x1(model, series_df, run_times, fold_id="wf_2025", trained_through=tt, enforce_oof_gap=True)
    assert len(df) == 3
    pq_path = write_x1_scores(df, tmp_path / "x1_scores.parquet", allow_live=False)
    loaded = read_parquet(pq_path, "scores")
    validate_scores(loaded, enforce_oof_gap=True, allow_live=False)
    assert np.allclose(df["value"].to_numpy(), loaded["value"].to_numpy(), atol=0.0)


def test_x1_label_builder_and_real_dataset_rejection() -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    synth = build_btc_20d_scaled_labels(series_df)
    assert not synth.empty
    assert (synth["label_end_time"] > synth["run_time"]).all()
    cfg = load_x1_config(tiny=True)
    with pytest.raises(ValueError, match="No labels found"):
        build_x1_dataset_from_tables(series_df, tables["labels"], cfg, allow_synthetic_btc_labels=False)


# ---------------------------------------------------------------------------
# Model X4 tests
# ---------------------------------------------------------------------------


def test_x4_wiring_schema_and_10_economies() -> None:
    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]
    cfg = load_x4_config(tiny=True)
    model, _ = x4_train_smoke(n_samples=32, use_tiny=True)

    spec = WIRING_TABLE["X4"]
    assert spec.upstream_scores == ("X3",)
    assert set(spec.raw_inputs) == set(FULL_MACRO_SET_RAW)
    assert len(spec.raw_inputs) == 16
    assert tuple(X4_ECONOMIES) == ("CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW")

    rt = pd.Timestamp(scores_df.loc[scores_df["model_id"] == "X3", "run_time"].max()).tz_convert("UTC")
    tt_live = subtract_xnys_sessions(rt, 11)
    score_in, raw_in = extract_x4_inputs_from_tables(series_df, scores_df, rt, cfg)
    assert set(score_in.keys()) == {"X3"}
    assert set(raw_in.keys()) == set(FULL_MACRO_SET_RAW)

    # Default model.trained_through (> rt in fake_data because gdp_first_pub has +20d known_time lag) must be rejected
    if model.trained_through is not None and model.trained_through > rt:
        with pytest.raises(ContractViolationError, match="trained_through > run_time"):
            model.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="live")

    out = model.predict(
        run_time=rt,
        score_inputs=score_in,
        raw_inputs=raw_in,
        fold_id="live",
        trained_through=tt_live,
    )
    assert list(out.columns) == list(SCORES_COLUMNS)
    assert len(out) == 10
    assert set(out["asset_id"].tolist()) == set(X4_ECONOMIES)
    assert (out["model_id"] == "X4").all()
    assert (out["output_name"] == "gdp_projection").all()
    assert out["value"].dtype == np.float64
    assert out["missing_flag"].dtype == np.int8
    assert (out["missing_flag"] == 0).all()
    assert np.isfinite(out["value"].to_numpy()).all()

    # Reject unexpected upstream score
    bad_scores = dict(score_in)
    bad_scores["P1"] = pd.DataFrame()
    with pytest.raises(ValueError, match="unexpected upstream score"):
        model.predict(run_time=rt, score_inputs=bad_scores, raw_inputs=raw_in)

    # Reject missing required X3 key
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs={}, raw_inputs=raw_in)

    # Reject unlisted raw input
    bad_raw = dict(raw_in)
    bad_raw["bogus_macro"] = None
    with pytest.raises(ValueError, match="unexpected raw input"):
        model.predict(run_time=rt, score_inputs=score_in, raw_inputs=bad_raw)

    # Reject <10 XNYS purge gap on non-live fold
    with pytest.raises(ContractViolationError, match="purge gap violation"):
        model.predict(
            run_time=rt,
            score_inputs=score_in,
            raw_inputs=raw_in,
            fold_id="wf_2025",
            trained_through=subtract_xnys_sessions(rt, 5),
        )

    # Check normalized exponential Almon lag weights sum to 1 per series
    almon = model.get_almon_weights()
    for freq in ("daily", "monthly", "quarterly"):
        for series_name, weights in almon[freq].items():
            assert np.isclose(sum(weights), 1.0, atol=1e-5), f"{freq}.{series_name} weights do not sum to 1"


def test_x4_memorizes_32_fake_examples_and_almon_learns() -> None:
    model, metrics = x4_train_smoke(n_samples=32, use_tiny=True)
    assert metrics["n_samples"] == 32.0
    assert metrics["final_mse"] < metrics["init_mse"] * 0.05
    assert metrics["train_r2"] > 0.95
    assert next(model.net.parameters()).device.type == "cpu"

    # Full config parameter count check
    full_model = X4GDPProjectionModel(config=load_x4_config(tiny=False))
    assert full_model.count_parameters() > 0
    assert model.count_parameters() == full_model.count_parameters()


def test_x4_missing_x3_and_missing_macro_branches() -> None:
    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]
    cfg = load_x4_config(tiny=True)
    model, _ = x4_train_smoke(n_samples=32, use_tiny=True)
    rt = pd.Timestamp(scores_df.loc[scores_df["model_id"] == "X3", "run_time"].max()).tz_convert("UTC")
    tt_live = subtract_xnys_sessions(rt, 11)
    score_in, raw_in = extract_x4_inputs_from_tables(series_df, scores_df, rt, cfg)

    # X3 flagged missing (missing_flag=1)
    x3_missing = _make_x3_df(rt, values=(999.0, 999.0, 999.0, 999.0), missing_flag=1, fold_id="live")
    pack_miss = inputs_to_x4_tensors({"X3": x3_missing}, raw_in, rt, cfg)
    assert np.all(pack_miss["x3_m"] == 1.0)
    assert np.all(pack_miss["x3_x"] == 0.0)
    out_x3_flag = model.predict(
        run_time=rt, score_inputs={"X3": x3_missing}, raw_inputs=raw_in, fold_id="live", trained_through=tt_live
    )
    assert len(out_x3_flag) == 10
    assert np.isfinite(out_x3_flag["value"].to_numpy()).all()
    assert (out_x3_flag["missing_flag"] == 0).all()

    # X3 is None -> identical to missing_flag=1!
    out_x3_none = model.predict(
        run_time=rt, score_inputs={"X3": None}, raw_inputs=raw_in, fold_id="live", trained_through=tt_live
    )
    assert np.allclose(out_x3_flag["value"].to_numpy(), out_x3_none["value"].to_numpy(), atol=1e-7)

    # Scattered NaN / Inf values in raw macro inputs
    noisy_raw = {k: v.copy() for k, v in raw_in.items()}
    for k in ("dollar_value", "move_index", "crypto_performance", "foreign_cb_sentiment_and_rates"):
        df = noisy_raw[k]
        if not df.empty:
            df.iloc[0, df.columns.get_loc("value")] = np.nan
            if len(df) > 1:
                df.iloc[1, df.columns.get_loc("value")] = np.inf
    out_noisy = model.predict(
        run_time=rt, score_inputs=score_in, raw_inputs=noisy_raw, fold_id="live", trained_through=tt_live
    )
    assert np.isfinite(out_noisy["value"].to_numpy()).all()

    # All macro + X3 missing -> finite outputs and missing_flag=1 for all 10 economies
    all_none_raw = {k: None for k in FULL_MACRO_SET_RAW}
    out_all_miss = model.predict(
        run_time=rt, score_inputs={"X3": None}, raw_inputs=all_none_raw, fold_id="live", trained_through=tt_live
    )
    assert len(out_all_miss) == 10
    assert np.isfinite(out_all_miss["value"].to_numpy()).all()
    assert (out_all_miss["missing_flag"] == 1).all()


def test_x4_save_reload_identical_outputs(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]
    cfg = load_x4_config(tiny=True)
    model, _ = x4_train_smoke(n_samples=32, use_tiny=True)
    rt = pd.Timestamp(scores_df.loc[scores_df["model_id"] == "X3", "run_time"].max()).tz_convert("UTC")
    tt_live = subtract_xnys_sessions(rt, 11)
    score_in, raw_in = extract_x4_inputs_from_tables(series_df, scores_df, rt, cfg)

    ckpt_dir = tmp_path / "x4_ckpt"
    model.save(ckpt_dir)
    reloaded = X4GDPProjectionModel.load(ckpt_dir, device="cpu")

    p1 = model.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="live", trained_through=tt_live)
    p2 = reloaded.predict(
        run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="live", trained_through=tt_live
    )
    assert np.allclose(p1["value"].to_numpy(), p2["value"].to_numpy(), atol=1e-7, rtol=0.0)


def test_x4_point_in_time_no_lookahead_and_first_published() -> None:
    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]
    cfg = load_x4_config(tiny=True)
    rt = pd.Timestamp(scores_df.loc[scores_df["model_id"] == "X3", "run_time"].iloc[2]).tz_convert("UTC")

    s_clean, r_clean = extract_x4_inputs_from_tables(series_df, scores_df, rt, cfg)
    pack_clean = inputs_to_x4_tensors(s_clean, r_clean, rt, cfg)

    # Corrupt future series & future X3 scores, plus append a GDP revision
    tampered_s = series_df.copy()
    tampered_s.loc[tampered_s["known_time"] > rt, "value"] = tampered_s.loc[tampered_s["known_time"] > rt, "value"] + 1e6
    gdp_past = tampered_s.loc[(tampered_s["asset_id"] == "US") & (tampered_s["field"] == "gdp_first_pub") & (tampered_s["known_time"] <= rt)].iloc[-1:].copy()
    gdp_past["known_time"] = rt - pd.Timedelta(seconds=1)
    gdp_past["value"] = 88.8
    gdp_past["source"] = "z_gdp_revision"
    tampered_s = pd.concat([tampered_s, gdp_past], ignore_index=True)

    tampered_sc = scores_df.copy()
    tampered_sc.loc[(tampered_sc["model_id"] == "X3") & (tampered_sc["run_time"] > rt), "value"] = 12345.0

    s_tamp, r_tamp = extract_x4_inputs_from_tables(tampered_s, tampered_sc, rt, cfg)
    pack_tamp = inputs_to_x4_tensors(s_tamp, r_tamp, rt, cfg)

    for key in ("daily_x", "daily_m", "monthly_x", "monthly_m", "quarterly_x", "quarterly_m", "x3_x", "x3_m"):
        assert np.allclose(pack_clean[key], pack_tamp[key], atol=0.0, rtol=0.0), f"Leak detected in X4 {key}"


def test_x4_lock_smoke_cli_and_score_parquet_roundtrip(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]
    cfg = load_x4_config(tiny=True)
    model = X4GDPProjectionModel(config=cfg)
    missing_gate = tmp_path / "no_gate.json"

    with pytest.raises(DataGateLockedError):
        model.fit({}, gate_path=missing_gate)
    with pytest.raises(DataGateLockedError):
        x4_train_real(gate_path=missing_gate)
    with pytest.raises(DataGateLockedError):
        x4_main([])

    out_dir = tmp_path / "x4_cli_out"
    metrics = x4_main(["--smoke", "--out-dir", str(out_dir), "--n-samples", "32"])
    assert metrics["train_r2"] > 0.95
    assert (out_dir / "weights.pt").is_file()
    assert (out_dir / "metadata.json").is_file()

    # Parquet roundtrip across 2 run_times -> 20 rows (10 economies x 2)
    loaded_model = X4GDPProjectionModel.load(out_dir, device="cpu")
    x3_times = sorted(scores_df.loc[scores_df["model_id"] == "X3", "run_time"].unique())
    rts = [pd.Timestamp(t).tz_convert("UTC") for t in x3_times[-2:]]
    tt = subtract_xnys_sessions(rts[0], 11)
    scored = score_x4(loaded_model, series_df, scores_df, rts, fold_id="wf_2025", trained_through=tt, enforce_oof_gap=True)
    assert len(scored) == 20
    pq_path = write_x4_scores(scored, tmp_path / "x4_scores.parquet", allow_live=False)
    back = read_parquet(pq_path, "scores")
    validate_scores(back, enforce_oof_gap=True, allow_live=False)
    assert np.allclose(scored["value"].to_numpy(), back["value"].to_numpy(), atol=0.0)

    # Reject bad X3 OOF gap when building dataset
    bad_x3 = scores_df.loc[scores_df["model_id"] == "X3"].copy()
    bad_x3["trained_through"] = bad_x3["run_time"] - pd.Timedelta(days=1)
    synth_lbl = build_gdp_target_labels(series_df)
    with pytest.raises(ContractViolationError, match="purge gap violation"):
        build_x4_dataset_from_tables(
            series_df,
            bad_x3,
            synth_lbl,
            cfg,
            enforce_x3_oof_gap=True,
        )
