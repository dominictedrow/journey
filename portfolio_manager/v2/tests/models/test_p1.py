"""Tests for Model P1 (S&P 500 tracker — TimeXer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from contracts.calendar import subtract_xnys_sessions
from contracts.schemas import SCORES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError
from src.models.p1 import (
    P1_RAW_INPUT_KEYS,
    P1TimeXerModel,
    build_p1_dataset_from_tables,
    extract_p1_raw_inputs_from_series,
    load_p1_config,
    raw_inputs_to_tensors,
    score_p1,
    train_real,
    train_smoke,
    write_p1_scores,
)
from src.models.p1.train import main as train_main
from tests.fake_data.loader import load_fake_tables


def _make_array_raw_inputs(
    seed: int = 0,
    batch: int = 1,
    *,
    len_30m: int = 26,
    len_1d: int = 60,
    exog_len: int = 60,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    return {
        "spy_candles": {
            "candles_30m": rng.normal(0.0, 0.01, size=(batch, len_30m, 2)).astype(np.float32),
            "candles_1d": rng.normal(0.0, 0.02, size=(batch, len_1d, 5)).astype(np.float32),
        },
        "commodity_changes": rng.normal(0.0, 0.01, size=(batch, exog_len, 6)).astype(np.float32),
        "crypto_changes": rng.normal(0.0, 0.03, size=(batch, exog_len, 3)).astype(np.float32),
        "volume": rng.normal(0.0, 0.2, size=(batch, exog_len, 1)).astype(np.float32),
        "earnings": rng.normal(2.5, 0.5, size=(batch, exog_len, 1)).astype(np.float32),
        "interest_rate_movement": rng.normal(0.0, 0.05, size=(batch, exog_len, 4)).astype(np.float32),
        "global_liquidity": rng.normal(0.0, 0.1, size=(batch, exog_len, 1)).astype(np.float32),
    }


def _make_synthetic_batch(n_samples: int = 32, seed: int = 123) -> dict[str, torch.Tensor]:
    raw = _make_array_raw_inputs(seed=seed, batch=n_samples)
    cfg = load_p1_config(tiny=True)
    tensors = raw_inputs_to_tensors(raw, config=cfg)
    rng = np.random.default_rng(seed + 1)
    y = rng.normal(0.0, 1.0, size=(n_samples,)).astype(np.float32)
    tensors["y"] = torch.from_numpy(y)
    tensors["trained_through"] = pd.Timestamp("2025-05-01T20:00:00Z")
    return tensors


def test_parameter_counts_full_and_tiny() -> None:
    full_model = P1TimeXerModel(load_p1_config(tiny=False))
    tiny_model = P1TimeXerModel(load_p1_config(tiny=True))
    full_params = full_model.count_parameters()
    tiny_params = tiny_model.count_parameters()
    assert 50_000 <= full_params <= 1_000_000, f"Full P1 param count out of range: {full_params}"
    assert 1_000 <= tiny_params < 50_000, f"Tiny P1 param count unexpected: {tiny_params}"
    assert next(full_model.net.parameters()).device.type == "cpu"
    assert next(tiny_model.net.parameters()).device.type == "cpu"


def test_wiring_inputs_and_output_schema() -> None:
    spec = WIRING_TABLE["P1"]
    assert spec.upstream_scores == ()
    assert set(P1_RAW_INPUT_KEYS) == set(spec.raw_inputs)

    model = P1TimeXerModel(load_p1_config(tiny=True))
    assert model.model_id == "P1"
    raw = _make_array_raw_inputs(seed=7, batch=1)
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 11)

    # Exact valid OOF call
    df = model.predict(
        run_time=rt,
        score_inputs={},
        raw_inputs=raw,
        fold_id="wf_test_1",
        trained_through=tt,
    )
    assert list(df.columns) == list(SCORES_COLUMNS)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["model_id"] == "P1"
    assert row["output_name"] == "sp500_score"
    assert row["asset_id"] == "SPY"
    assert row["missing_flag"] == 0
    assert df["value"].dtype == np.float64
    assert df["missing_flag"].dtype == np.int8
    assert str(df["run_time"].dt.tz).upper() == "UTC"
    assert str(df["trained_through"].dt.tz).upper() == "UTC"
    assert np.isfinite(row["value"])
    validate_scores(df, enforce_oof_gap=True, allow_live=False)

    # Rejects any upstream score
    with pytest.raises(ValueError, match="Wiring violation"):
        model.predict(run_time=rt, score_inputs={"N1": pd.DataFrame()}, raw_inputs=raw)

    # Rejects any unlisted raw input
    bad_raw = dict(raw)
    bad_raw["unlisted_macro"] = np.zeros((1, 60, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="Wiring violation"):
        model.predict(run_time=rt, score_inputs={}, raw_inputs=bad_raw)

    # Rejects missing required raw input key
    incomplete_raw = {k: v for k, v in raw.items() if k != "global_liquidity"}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs={}, raw_inputs=incomplete_raw)

    # Rejects naive timestamp
    with pytest.raises(ContractViolationError):
        model.predict(
            run_time=pd.Timestamp("2025-06-20 20:00:00"),
            score_inputs={},
            raw_inputs=raw,
        )

    # Rejects OOF purge gap violation (< 10 XNYS sessions)
    too_close_tt = subtract_xnys_sessions(rt, 5)
    with pytest.raises(ContractViolationError, match="purge gap"):
        model.predict(
            run_time=rt,
            score_inputs={},
            raw_inputs=raw,
            fold_id="wf_bad_gap",
            trained_through=too_close_tt,
        )

    # Rejects batch > 1 on single run_time predict()
    with pytest.raises(ValueError, match="batch size 1"):
        model.predict(run_time=rt, score_inputs={}, raw_inputs=_make_array_raw_inputs(batch=2))

    # Live call passes allow_live check
    df_live = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw, fold_id="live")
    assert df_live.iloc[0]["fold_id"] == "live"
    validate_scores(df_live, enforce_oof_gap=True, allow_live=True)


def test_memorizes_32_fake_data_examples_and_learns_all_branches() -> None:
    tables = load_fake_tables()
    cfg = load_p1_config(tiny=True)
    ds = build_p1_dataset_from_tables(tables["series"], tables["labels"], cfg, max_samples=32)
    assert ds["y"].shape[0] == 32
    assert ds["x_30m"].shape == (32, 26, 2)
    assert ds["x_1d"].shape == (32, 60, 5)
    assert ds["x_exog"].shape == (32, 60, 16)

    model = P1TimeXerModel(cfg)
    # Verify gradients reach 30m patch, 1d patch, exogenous embedding, and cross-attention
    x30 = ds["x_30m"][:4].clone()
    m30 = ds["m_30m"][:4].clone()
    x1d = ds["x_1d"][:4].clone()
    m1d = ds["m_1d"][:4].clone()
    xex = ds["x_exog"][:4].clone()
    mex = ds["m_exog"][:4].clone()
    pred = model.net(x30, m30, x1d, m1d, xex, mex)
    pred.mean().backward()
    assert model.net.patch_1d.proj.weight.grad is not None
    assert model.net.exog_embed.proj.weight.grad is not None
    assert model.net.layers[0].cross_attn.out_proj.weight.grad is not None
    assert model.net.glb_token.grad is not None
    assert float(model.net.exog_embed.proj.weight.grad.abs().sum().item()) > 0.0
    model.net.zero_grad(set_to_none=True)

    # Also confirm 30m branch receives gradient when 30m bars are non-missing
    syn_ds = _make_synthetic_batch(n_samples=32, seed=99)
    syn_pred = model.net(
        syn_ds["x_30m"][:4],
        syn_ds["m_30m"][:4],
        syn_ds["x_1d"][:4],
        syn_ds["m_1d"][:4],
        syn_ds["x_exog"][:4],
        syn_ds["m_exog"][:4],
    )
    syn_pred.mean().backward()
    assert model.net.patch_30m.proj.weight.grad is not None
    assert float(model.net.patch_30m.proj.weight.grad.abs().sum().item()) > 0.0
    model.net.zero_grad(set_to_none=True)

    metrics = model.fit_smoke(ds)
    assert next(model.net.parameters()).device.type == "cpu"
    assert metrics["mse_reduction_frac"] > 0.80, f"Expected >80% MSE drop on 32 fake examples, got {metrics}"
    assert metrics["r2"] > 0.80, f"Expected R2 > 0.80, got {metrics}"


def test_missing_values_nans_and_skipped_branches() -> None:
    model = P1TimeXerModel(load_p1_config(tiny=True))
    rt = pd.Timestamp("2025-06-30T20:00:00Z")

    # 1. Scattered NaNs and Infs across all arrays
    noisy = _make_array_raw_inputs(seed=11, batch=1)
    spy_dict = noisy["spy_candles"]
    assert isinstance(spy_dict, dict)
    spy_dict["candles_30m"][0, ::2, :] = np.nan
    spy_dict["candles_1d"][0, 5:15, 1:3] = np.inf
    noisy["commodity_changes"][0, :, 0] = np.nan  # type: ignore[index]
    noisy["interest_rate_movement"][0, -10:, :] = -np.inf  # type: ignore[index]
    df_noisy = model.predict(run_time=rt, score_inputs={}, raw_inputs=noisy, fold_id="live")
    assert np.isfinite(df_noisy["value"].to_numpy()).all()
    assert int(df_noisy.iloc[0]["missing_flag"]) == 0

    # 2. All exogenous branches skipped (None)
    exog_skipped = _make_array_raw_inputs(seed=11, batch=1)
    for k in P1_RAW_INPUT_KEYS:
        if k != "spy_candles":
            exog_skipped[k] = None
    df_exog_skip = model.predict(run_time=rt, score_inputs={}, raw_inputs=exog_skipped, fold_id="live")
    assert np.isfinite(df_exog_skip["value"].to_numpy()).all()
    assert int(df_exog_skip.iloc[0]["missing_flag"]) == 0

    # 3. Missing 30m candles only (1d present)
    no_30m = _make_array_raw_inputs(seed=11, batch=1)
    no_30m["spy_candles"] = {"candles_30m": None, "candles_1d": spy_dict["candles_1d"]}
    df_no30 = model.predict(run_time=rt, score_inputs={}, raw_inputs=no_30m, fold_id="live")
    assert np.isfinite(df_no30["value"].to_numpy()).all()
    assert int(df_no30.iloc[0]["missing_flag"]) == 0

    # 4. Completely missing SPY candles -> finite output with missing_flag == 1
    no_spy = _make_array_raw_inputs(seed=11, batch=1)
    no_spy["spy_candles"] = None
    df_nospy = model.predict(run_time=rt, score_inputs={}, raw_inputs=no_spy, fold_id="live")
    assert np.isfinite(df_nospy["value"].to_numpy()).all()
    assert int(df_nospy.iloc[0]["missing_flag"]) == 1

    # 5. All inputs None (100% missing) -> finite output with missing_flag == 1
    all_none = {k: None for k in P1_RAW_INPUT_KEYS}
    df_all_none = model.predict(run_time=rt, score_inputs={}, raw_inputs=all_none, fold_id="live")
    assert np.isfinite(df_all_none["value"].to_numpy()).all()
    assert int(df_all_none.iloc[0]["missing_flag"]) == 1

    # 6. Empty DataFrames from series table -> finite output with missing_flag == 1
    tables = load_fake_tables()
    empty_series = tables["series"].iloc[0:0].copy()
    raw_empty = extract_p1_raw_inputs_from_series(empty_series, rt, model.config)
    df_empty = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw_empty, fold_id="live")
    assert np.isfinite(df_empty["value"].to_numpy()).all()
    assert int(df_empty.iloc[0]["missing_flag"]) == 1


def test_save_and_reload_identical_outputs(tmp_path: Path) -> None:
    ds = _make_synthetic_batch(n_samples=32, seed=5)
    model = P1TimeXerModel(load_p1_config(tiny=True))
    model.fit_smoke(ds)

    rt = pd.Timestamp("2025-06-30T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)
    raw = _make_array_raw_inputs(seed=21, batch=1)
    raw_nan = _make_array_raw_inputs(seed=22, batch=1)
    raw_nan["earnings"] = None
    raw_nan["commodity_changes"][0, 3, 2] = np.nan  # type: ignore[index]

    ref_clean = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw, fold_id="wf_1", trained_through=tt)
    ref_nan = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw_nan, fold_id="wf_1", trained_through=tt)

    # Directory checkpoint
    dir_ckpt = model.save(tmp_path / "p1_ckpt")
    assert (dir_ckpt / "weights.pt").is_file()
    assert (dir_ckpt / "metadata.json").is_file()
    loaded_dir = P1TimeXerModel.load(dir_ckpt)
    out_dir_clean = loaded_dir.predict(
        run_time=rt, score_inputs={}, raw_inputs=raw, fold_id="wf_1", trained_through=tt
    )
    out_dir_nan = loaded_dir.predict(
        run_time=rt, score_inputs={}, raw_inputs=raw_nan, fold_id="wf_1", trained_through=tt
    )
    assert np.allclose(ref_clean["value"], out_dir_clean["value"], atol=1e-6, rtol=0.0)
    assert np.allclose(ref_nan["value"], out_dir_nan["value"], atol=1e-6, rtol=0.0)
    assert loaded_dir.trained_through == model.trained_through

    # Single .pt file checkpoint
    pt_ckpt = model.save(tmp_path / "p1_model.pt")
    assert pt_ckpt.is_file()
    loaded_pt = P1TimeXerModel.load(pt_ckpt)
    out_pt_clean = loaded_pt.predict(
        run_time=rt, score_inputs={}, raw_inputs=raw, fold_id="wf_1", trained_through=tt
    )
    assert np.allclose(ref_clean["value"], out_pt_clean["value"], atol=1e-6, rtol=0.0)


def test_data_gate_lock_and_smoke_cli(tmp_path: Path) -> None:
    ds = _make_synthetic_batch(n_samples=32, seed=1)
    model = P1TimeXerModel(load_p1_config(tiny=True))
    missing_gate = tmp_path / "missing_gate.json"

    with pytest.raises(DataGateLockedError):
        model.fit(ds, gate_path=missing_gate, device="cpu")

    with pytest.raises(DataGateLockedError):
        train_real(gate_path=missing_gate, out_dir=tmp_path / "real_out")

    with pytest.raises(DataGateLockedError):
        train_main(["--out-dir", str(tmp_path / "cli_real")])

    # Smoke train & CLI --smoke succeed on CPU with fake data
    smoke_dir = tmp_path / "smoke_ckpt"
    smoke_model, metrics = train_smoke(out_dir=smoke_dir, n_samples=32, use_tiny=True)
    assert smoke_dir.is_dir()
    assert metrics["mse_reduction_frac"] > 0.80
    assert next(smoke_model.net.parameters()).device.type == "cpu"

    cli_dir = tmp_path / "cli_smoke_ckpt"
    cli_metrics = train_main(["--smoke", "--out-dir", str(cli_dir), "--n-samples", "32"])
    assert cli_dir.is_dir()
    assert cli_metrics["mse_reduction_frac"] > 0.80


def test_point_in_time_no_lookahead_and_first_published_macro() -> None:
    tables = load_fake_tables()
    series = tables["series"].copy()
    cfg = load_p1_config(tiny=True)
    model = P1TimeXerModel(cfg)
    rt = pd.Timestamp("2025-05-15T20:00:00Z")

    raw_base = extract_p1_raw_inputs_from_series(series, rt, cfg)
    t_base = raw_inputs_to_tensors(raw_base, config=cfg, run_time=rt)
    p_base = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw_base, fold_id="live")

    # Mutate all future rows (known_time > rt) drastically
    corrupted = series.copy()
    fut_mask = corrupted["known_time"] > rt
    assert fut_mask.any()
    corrupted.loc[fut_mask, "value"] = 999999.0

    # Also append a post-hoc macro revision for an old event_time with later known_time <= rt
    # (first-published rule must ignore later revisions of global_liquidity)
    old_liq = series.loc[(series["asset_id"] == "MACRO") & (series["field"] == "global_liquidity")].iloc[0].copy()
    rev_row = old_liq.copy()
    rev_row["known_time"] = old_liq["known_time"] + pd.Timedelta(days=1)
    rev_row["value"] = float(old_liq["value"]) + 5000.0
    corrupted = pd.concat([corrupted, pd.DataFrame([rev_row])], ignore_index=True)

    raw_mod = extract_p1_raw_inputs_from_series(corrupted, rt, cfg)
    t_mod = raw_inputs_to_tensors(raw_mod, config=cfg, run_time=rt)
    p_mod = model.predict(run_time=rt, score_inputs={}, raw_inputs=raw_mod, fold_id="live")

    for k in ("x_30m", "m_30m", "x_1d", "m_1d", "x_exog", "m_exog"):
        assert torch.equal(t_base[k], t_mod[k]), f"Lookahead/revision leak detected in tensor {k}"
    assert float(p_base.iloc[0]["value"]) == float(p_mod.iloc[0]["value"])


def test_score_p1_and_parquet_roundtrip(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series = tables["series"]
    labels = tables["labels"]
    cfg = load_p1_config(tiny=True)
    model = P1TimeXerModel(cfg)
    ds = build_p1_dataset_from_tables(series, labels, cfg, max_samples=32)
    model.fit_smoke(ds)

    spy_times = sorted(
        labels.loc[
            (labels["asset_id"] == "SPY") & (labels["label_name"] == "scaled_5d_return"), "run_time"
        ].unique()
    )
    eval_times = spy_times[-3:]
    tt = subtract_xnys_sessions(pd.Timestamp(eval_times[0]).tz_convert("UTC"), 11)

    scores_df = score_p1(model, series, eval_times, fold_id="wf_oof_1", trained_through=tt)
    assert len(scores_df) == 3
    assert set(scores_df["output_name"]) == {"sp500_score"}
    assert set(scores_df["asset_id"]) == {"SPY"}
    validate_scores(scores_df, enforce_oof_gap=True, allow_live=False)

    pq_path = write_p1_scores(scores_df, tmp_path / "p1_scores.parquet", allow_live=False)
    reloaded = read_parquet(pq_path, "scores")
    assert len(reloaded) == 3
    assert np.allclose(reloaded["value"], scores_df["value"], atol=1e-12, rtol=0.0)
    validate_scores(reloaded, enforce_oof_gap=True, allow_live=False)
