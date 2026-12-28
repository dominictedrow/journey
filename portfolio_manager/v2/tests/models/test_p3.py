"""Tests for Wave 1 Task M3: Model P3 (Crypto tracker — Mamba-style selective SSM)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from contracts.calendar import subtract_xnys_sessions
from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS
from contracts.validators import validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError, enforce_cpu_when_locked
from src.models.p3 import (
    COND_RAW_KEYS,
    MambaEncoder,
    P3FeatureScaler,
    P3Model,
    build_p3_batch_from_tables,
    extract_p3_features_at_time,
    load_p3_config,
    make_synthetic_p3_dataset,
    score_p3,
    train_p3,
    train_smoke,
)
from src.models.p3.train import main as train_main
from tests.fake_data.loader import load_fake_tables


def test_subclass_and_wiring_table_exact_match_and_rejects_unlisted_inputs() -> None:
    cfg = load_p3_config(tiny=True)
    model = P3Model(config=cfg, tiny=True)
    assert isinstance(model, BaseV2Model)
    assert model.model_id == "P3"
    assert model.output_name == "crypto_market_score"
    assert WIRING_TABLE["P3"].upstream_scores == ("P1", "P2")
    assert WIRING_TABLE["P3"].raw_inputs == (
        "crypto_core_candles",
        "sp500_change",
        "intl_changes",
        "commodity_changes",
        "volume",
        "earnings",
        "interest_rate_movement",
        "global_liquidity",
    )

    batch = make_synthetic_p3_dataset(n_samples=2, seed=7, config=cfg)
    assert set(batch["score_inputs"].keys()) == set(WIRING_TABLE["P3"].upstream_scores)
    assert set(batch["raw_inputs"].keys()) == set(WIRING_TABLE["P3"].raw_inputs)
    assert set(COND_RAW_KEYS) == set(WIRING_TABLE["P3"].raw_inputs) - {"crypto_core_candles"}

    # Exact wiring inputs pass cleanly
    preds = model.predict_tensor(
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
    )
    assert preds.shape == (2,)
    assert np.isfinite(preds).all()

    # Rejects unlisted upstream score (e.g., P4, N1, P3)
    for bad_score in ("P4", "N1", "P3"):
        bad_scores = {**batch["score_inputs"], bad_score: {"value": np.zeros((2, 1)), "missing_flag": np.zeros((2, 1))}}
        with pytest.raises(ValueError, match="unexpected upstream score"):
            model.predict_tensor(score_inputs=bad_scores, raw_inputs=batch["raw_inputs"])

    # Rejects unlisted raw input (e.g., spy_candles, crypto_changes, extra_feature)
    for bad_raw in ("spy_candles", "crypto_changes", "extra_feature"):
        bad_raws = {**batch["raw_inputs"], bad_raw: np.zeros((2, 2), dtype=np.float32)}
        with pytest.raises(ValueError, match="unexpected raw input"):
            model.predict_tensor(score_inputs=batch["score_inputs"], raw_inputs=bad_raws)

    # Rejects missing required upstream score or raw input
    missing_p2 = {"P1": batch["score_inputs"]["P1"]}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict_tensor(score_inputs=missing_p2, raw_inputs=batch["raw_inputs"])

    missing_liq = {k: v for k, v in batch["raw_inputs"].items() if k != "global_liquidity"}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict_tensor(score_inputs=batch["score_inputs"], raw_inputs=missing_liq)


def test_output_schema_and_single_scalar_per_runtime() -> None:
    cfg = load_p3_config(tiny=True)
    model = P3Model(config=cfg, tiny=True)
    batch = make_synthetic_p3_dataset(n_samples=1, seed=11, config=cfg)
    rt = pd.Timestamp("2025-01-15T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 11)

    df_oof = model.predict(
        run_time=rt,
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
        fold_id="wf_2025",
        trained_through=tt,
    )
    assert list(df_oof.columns) == list(SCORES_COLUMNS)
    assert len(df_oof) == 1
    assert df_oof.iloc[0]["model_id"] == "P3"
    assert df_oof.iloc[0]["output_name"] == "crypto_market_score"
    assert df_oof.iloc[0]["asset_id"] == "BTC/USD"
    assert df_oof.iloc[0]["missing_flag"] == 0
    assert df_oof.iloc[0]["fold_id"] == "wf_2025"
    assert np.isfinite(df_oof.iloc[0]["value"])
    validate_scores(df_oof, enforce_oof_gap=True, allow_live=False)

    # Also verify optional CRYPTO_CORE override matches SCORES_SCHEMA
    cfg_core = {**cfg, "asset_id": "CRYPTO_CORE"}
    model_core = P3Model(config=cfg_core, tiny=True)
    df_live = model_core.predict(
        run_time=rt,
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
        fold_id="live",
        trained_through=rt,
    )
    assert len(df_live) == 1
    assert df_live.iloc[0]["asset_id"] == "CRYPTO_CORE"
    validate_scores(df_live, enforce_oof_gap=True, allow_live=True)


def test_parameter_count_ranges() -> None:
    cfg_default = load_p3_config(tiny=False)
    model_default = P3Model(config=cfg_default, tiny=False)
    assert 50_000 <= model_default.n_parameters <= 1_000_000

    cfg_tiny = load_p3_config(tiny=True)
    model_tiny = P3Model(config=cfg_tiny, tiny=True)
    assert 1_000 <= model_tiny.n_parameters < 50_000


def test_causal_conv_and_selective_ssm_no_future_leak() -> None:
    torch.manual_seed(0)
    enc = MambaEncoder(
        in_dim=9,
        d_model=16,
        n_layers=2,
        d_state=8,
        d_conv=4,
        expand=2,
        dt_rank=4,
        dt_min=1e-3,
        dt_max=1e-1,
        dropout=0.0,
    )
    enc.eval()
    x1 = torch.randn(2, 24, 9)
    x2 = x1.clone()
    cutoff = 12
    x2[:, cutoff + 1 :, :] = torch.randn(2, 24 - cutoff - 1, 9) * 5.0

    with torch.no_grad():
        y1 = enc(x1)
        y2 = enc(x2)

    assert torch.allclose(y1[:, : cutoff + 1, :], y2[:, : cutoff + 1, :], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y1[:, cutoff + 1 :, :], y2[:, cutoff + 1 :, :], atol=1e-4)


def test_pit_feature_extraction_ignores_future_known_time() -> None:
    tables = load_fake_tables()
    series = tables["series"].copy()
    rt = pd.Timestamp(series.loc[series["field"] == "close_1d", "event_time"].sort_values().unique()[-15])
    cfg = load_p3_config(tiny=True)

    _, raw_base = extract_p3_features_at_time(run_time=rt, series=series, config=cfg)

    # Inject extreme future rows with known_time > run_time (even if event_time <= run_time!)
    poison = pd.DataFrame(
        [
            {
                "asset_id": "BTC/USD",
                "event_time": rt,
                "known_time": rt + pd.Timedelta(seconds=1),
                "field": "close_1d",
                "value": 9_999_999.0,
                "source": "poison_future",
            },
            {
                "asset_id": "MACRO",
                "event_time": rt,
                "known_time": rt + pd.Timedelta(minutes=5),
                "field": "global_liquidity",
                "value": 999_999.0,
                "source": "poison_macro",
            },
        ]
    )
    series_poisoned = pd.concat([series, poison], ignore_index=True)
    _, raw_poison = extract_p3_features_at_time(run_time=rt, series=series_poisoned, config=cfg)

    for key in ("intraday_30m", "daily", "coin_missing_flag"):
        np.testing.assert_array_equal(
            raw_base["crypto_core_candles"][key],
            raw_poison["crypto_core_candles"][key],
        )
    for key in COND_RAW_KEYS:
        np.testing.assert_array_equal(raw_base[key], raw_poison[key])


def test_memorizes_32_fake_examples() -> None:
    cfg = load_p3_config(tiny=True)
    cfg["active_training"]["epochs"] = 80
    cfg["active_training"]["learning_rate"] = 0.01
    cfg["active_training"]["batch_size"] = 16
    cfg["active_training"]["upstream_missing_dropout"] = 0.0

    batch = make_synthetic_p3_dataset(n_samples=32, seed=42, config=cfg)
    model = P3Model(config=cfg, tiny=True)
    metrics = model.fit_smoke(batch)

    assert np.isfinite(metrics["initial_loss"])
    assert np.isfinite(metrics["final_loss"])
    assert metrics["final_loss"] < 0.05 * metrics["initial_loss"], f"Loss failed to drop sharply: {metrics}"
    assert metrics["train_r2"] > 0.90, f"R2 too low on 32 fake examples: {metrics}"


def test_missing_values_and_skipped_upstream_branches() -> None:
    cfg = load_p3_config(tiny=True)
    model = P3Model(config=cfg, tiny=True)
    batch = make_synthetic_p3_dataset(n_samples=4, seed=99, config=cfg, missing_prob=0.3)

    # 1. Both upstream scores None (skipped markets)
    out_none = model.predict_tensor(
        score_inputs={"P1": None, "P2": None},
        raw_inputs=batch["raw_inputs"],
    )
    assert out_none.shape == (4,)
    assert np.isfinite(out_none).all()

    # 2. P1/P2 flagged missing=1 with NaN/Inf values + NaN/Inf inside candles and conditioning
    poisoned_scores = {
        "P1": {
            "value": np.array([[np.nan], [np.inf], [-np.inf], [0.5]], dtype=np.float32),
            "missing_flag": np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float32),
        },
        "P2": {
            "value": np.full((4, 9), np.nan, dtype=np.float32),
            "missing_flag": np.ones((4, 9), dtype=np.float32),
        },
    }
    poisoned_raw = {
        "crypto_core_candles": {
            "intraday_30m": np.full_like(batch["raw_inputs"]["crypto_core_candles"]["intraday_30m"], np.nan),
            "daily": np.full_like(batch["raw_inputs"]["crypto_core_candles"]["daily"], np.inf),
            "coin_missing_flag": np.ones((4, 3), dtype=np.float32),
        },
        **{k: np.full_like(batch["raw_inputs"][k], np.nan) for k in COND_RAW_KEYS},
    }
    out_poison = model.predict_tensor(score_inputs=poisoned_scores, raw_inputs=poisoned_raw)
    assert out_poison.shape == (4,)
    assert np.isfinite(out_poison).all()

    # All 3 coins missing -> SCORES_SCHEMA row has missing_flag=1 and finite value
    single_raw = {
        "crypto_core_candles": {k: v[:1] for k, v in poisoned_raw["crypto_core_candles"].items()},
        **{k: v[:1] for k, v in poisoned_raw.items() if k != "crypto_core_candles"},
    }
    single_scores = {
        "P1": {"value": poisoned_scores["P1"]["value"][:1], "missing_flag": poisoned_scores["P1"]["missing_flag"][:1]},
        "P2": {"value": poisoned_scores["P2"]["value"][:1], "missing_flag": poisoned_scores["P2"]["missing_flag"][:1]},
    }
    df_miss = model.predict(
        run_time=pd.Timestamp("2025-02-01T20:00:00Z"),
        score_inputs=single_scores,
        raw_inputs=single_raw,
        fold_id="live",
    )
    assert df_miss.iloc[0]["missing_flag"] == 1
    assert np.isfinite(df_miss.iloc[0]["value"])

    # 3. Verify gradients flow into learned missing values when missing_flag=1
    model.network.train()
    model.network.zero_grad(set_to_none=True)
    cond_dim = int(sum(cfg["conditioning"]["dims"][k] for k in COND_RAW_KEYS))
    pred_grad = model.network(
        intraday_30m=torch.zeros(2, 96, 9),
        daily=torch.zeros(2, 60, 18),
        coin_missing_flag=torch.zeros(2, 3),
        p1_value=torch.tensor([[999.0], [float("nan")]]),
        p1_missing_flag=torch.tensor([[1.0], [1.0]]),
        p2_value=torch.zeros(2, 9),
        p2_missing_flag=torch.ones(2, 9),
        cond_raw=torch.zeros(2, cond_dim),
    )
    pred_grad.sum().backward()
    assert model.network.p1_missing_value.grad is not None
    assert torch.isfinite(model.network.p1_missing_value.grad).all()
    assert float(model.network.p1_missing_value.grad.abs().sum().item()) > 0.0
    assert model.network.p2_missing_values.grad is not None
    assert torch.isfinite(model.network.p2_missing_values.grad).all()
    assert float(model.network.p2_missing_values.grad.abs().sum().item()) > 0.0


def test_save_and_reload_identical_outputs(tmp_path: Path) -> None:
    cfg = load_p3_config(tiny=True)
    cfg["active_training"]["epochs"] = 10
    batch = make_synthetic_p3_dataset(n_samples=16, seed=123, config=cfg)

    model = P3Model(config=cfg, tiny=True)
    model.fit_smoke(batch)

    test_batch = make_synthetic_p3_dataset(n_samples=4, seed=456, config=cfg, missing_prob=0.25)
    preds_before = model.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )

    # Save & reload via directory checkpoint
    dir_ckpt = tmp_path / "p3_dir"
    model.save(dir_ckpt)
    loaded_dir = P3Model.load(dir_ckpt)
    preds_dir = loaded_dir.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )
    np.testing.assert_allclose(preds_before, preds_dir, rtol=1e-7, atol=1e-7)

    # Save & reload via explicit .pt file path
    pt_ckpt = tmp_path / "p3_model.pt"
    model.save(pt_ckpt)
    loaded_pt = P3Model.load(pt_ckpt)
    preds_pt = loaded_pt.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )
    np.testing.assert_allclose(preds_before, preds_pt, rtol=1e-7, atol=1e-7)

    # SCORES_SCHEMA DataFrame output matches identically
    rt = pd.Timestamp("2025-02-10T20:00:00Z")
    single_s = {
        "P1": {"value": test_batch["score_inputs"]["P1"]["value"][:1], "missing_flag": test_batch["score_inputs"]["P1"]["missing_flag"][:1]},
        "P2": {"value": test_batch["score_inputs"]["P2"]["value"][:1], "missing_flag": test_batch["score_inputs"]["P2"]["missing_flag"][:1]},
    }
    single_r = {
        "crypto_core_candles": {k: v[:1] for k, v in test_batch["raw_inputs"]["crypto_core_candles"].items()},
        **{k: v[:1] for k, v in test_batch["raw_inputs"].items() if k != "crypto_core_candles"},
    }
    df_orig = model.predict(run_time=rt, score_inputs=single_s, raw_inputs=single_r, fold_id="live")
    df_load = loaded_dir.predict(run_time=rt, score_inputs=single_s, raw_inputs=single_r, fold_id="live")
    pd.testing.assert_frame_equal(df_orig, df_load)


def test_p2_dataframe_9_etf_mapping_and_fallback() -> None:
    cfg = load_p3_config(tiny=True)
    model = P3Model(config=cfg, tiny=True)
    rt = pd.Timestamp("2025-03-03T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 11)

    # Real 9-ETF layout with EWJ and EWT present, other 7 absent -> no broadcast fallback
    p2_partial = pd.DataFrame(
        [
            {
                "run_time": rt,
                "model_id": "P2",
                "output_name": "intl_etf_score",
                "asset_id": "EWJ",
                "value": 0.42,
                "missing_flag": np.int8(0),
                "fold_id": "wf_2025",
                "trained_through": tt,
            },
            {
                "run_time": rt,
                "model_id": "P2",
                "output_name": "intl_etf_score",
                "asset_id": "EWT",
                "value": -0.75,
                "missing_flag": np.int8(0),
                "fold_id": "wf_2025",
                "trained_through": tt,
            },
        ]
    )
    vals, flags = model._extract_p2_arrays(p2_partial, batch_size=1, run_times=[rt], enforce_oof_gap=True, allow_live=False)
    etfs = cfg["assets"]["intl_etfs"]
    ewj_idx = etfs.index("EWJ")
    ewt_idx = etfs.index("EWT")
    assert np.isclose(vals[0, ewj_idx], 0.42)
    assert flags[0, ewj_idx] == 0.0
    assert np.isclose(vals[0, ewt_idx], -0.75)
    assert flags[0, ewt_idx] == 0.0
    for i in range(len(etfs)):
        if i not in (ewj_idx, ewt_idx):
            assert flags[0, i] == 1.0
            assert vals[0, i] == 0.0

    # Legacy fake_data layout (single aggregate row asset_id='SPY') -> clean broadcast across 9 slots
    p2_agg = pd.DataFrame(
        [
            {
                "run_time": rt,
                "model_id": "P2",
                "output_name": "intl_etf_score",
                "asset_id": "SPY",
                "value": 0.33,
                "missing_flag": np.int8(0),
                "fold_id": "wf_fake_1",
                "trained_through": tt,
            }
        ]
    )
    vals_agg, flags_agg = model._extract_p2_arrays(p2_agg, batch_size=1, run_times=[rt], enforce_oof_gap=True, allow_live=False)
    assert np.allclose(vals_agg, 0.33)
    assert np.all(flags_agg == 0.0)


def test_feature_scaler_preserves_flags_and_masks_nans() -> None:
    cfg = load_p3_config(tiny=True)
    batch = make_synthetic_p3_dataset(n_samples=8, seed=21, config=cfg, missing_prob=0.25)
    # Inject NaN into a flagged candle slot and verify scaler never produces NaN stats
    batch["raw_inputs"]["crypto_core_candles"]["daily"][0, 0, 0] = np.nan
    batch["raw_inputs"]["crypto_core_candles"]["daily"][0, 0, 5] = 1.0
    scaler = P3FeatureScaler.fit(batch["raw_inputs"])
    assert np.isfinite(scaler.daily_mean).all()
    assert np.isfinite(scaler.daily_std).all()
    scaled = scaler.transform_raw_inputs(batch["raw_inputs"])
    assert np.isfinite(scaled["crypto_core_candles"]["daily"]).all()
    assert scaled["crypto_core_candles"]["daily"][0, 0, 5] == 1.0
    assert scaled["crypto_core_candles"]["daily"][0, 0, 0] == 0.0
    for k in COND_RAW_KEYS:
        half = batch["raw_inputs"][k].shape[-1] // 2
        orig_flags = (
            (batch["raw_inputs"][k][..., half:] > 0.5)
            | (~np.isfinite(batch["raw_inputs"][k][..., :half]))
        ).astype(np.float32)
        np.testing.assert_array_equal(scaled[k][..., half:], orig_flags)
        assert np.isfinite(scaled[k]).all()

    restored = P3FeatureScaler.from_dict(scaler.to_dict())
    np.testing.assert_allclose(scaler.daily_mean, restored.daily_mean)
    np.testing.assert_allclose(scaler.intra_std, restored.intra_std)


def test_cpu_smoke_on_fake_parquet_tables_and_scoring(tmp_path: Path) -> None:
    out_dir = tmp_path / "p3_smoke_ckpt"
    res = train_smoke(n_samples=32, tiny=True, out_dir=out_dir, use_fake_tables=True)
    assert res["model_id"] == "P3"
    assert res["device"] == "cpu"
    assert res["checkpoint"] is not None
    assert np.isfinite(res["metrics"]["final_loss"])

    tables = load_fake_tables()
    cfg = load_p3_config(tiny=True)
    crypto_rts = sorted(
        tables["labels"].loc[
            (tables["labels"]["label_name"] == cfg["label_name"])
            & (tables["labels"]["asset_id"].isin(cfg["assets"]["crypto_core"])),
            "run_time",
        ].unique()
    )
    scores_path = tmp_path / "p3_scores.parquet"
    df_scores = score_p3(
        model=out_dir,
        run_times=crypto_rts[-3:],
        series=tables["series"],
        p1_scores=tables["scores"],
        p2_scores=tables["scores"],
        fold_id="live",
        out_path=scores_path,
    )
    assert scores_path.is_file()
    assert len(df_scores) == 3
    assert set(df_scores["output_name"].unique()) == {"crypto_market_score"}
    assert np.isfinite(df_scores["value"]).all()
    validate_scores(df_scores, enforce_oof_gap=True, allow_live=True)

    # Verify batch target equals average of BTC/ETH/SOL scaled_7d_return
    batch = build_p3_batch_from_tables(
        run_times=crypto_rts[-2:],
        series=tables["series"],
        scores=tables["scores"],
        labels=tables["labels"],
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    for i, rt in enumerate(crypto_rts[-2:]):
        expected = tables["labels"].loc[
            (tables["labels"]["run_time"] == rt)
            & (tables["labels"]["label_name"] == cfg["label_name"])
            & (tables["labels"]["asset_id"].isin(cfg["assets"]["crypto_core"])),
            "value",
        ].mean()
        assert np.isclose(batch["targets"][i], expected, rtol=1e-5, atol=1e-5)


def test_real_training_lock_enforced(tmp_path: Path) -> None:
    missing_gate = tmp_path / "nonexistent_gate.json"
    with pytest.raises(DataGateLockedError):
        train_p3(gate_path=missing_gate)

    with pytest.raises(DataGateLockedError):
        train_main([])

    cfg = load_p3_config(tiny=True)
    model = P3Model(config=cfg, tiny=True)
    batch = make_synthetic_p3_dataset(n_samples=2, seed=1, config=cfg)
    with pytest.raises(DataGateLockedError):
        model.fit(batch, gate_path=missing_gate, device="cpu")

    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda", gate_path=missing_gate)
