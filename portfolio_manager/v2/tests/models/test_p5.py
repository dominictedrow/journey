"""Comprehensive tests for Wave 1 Task M5 — Model P5 (Fat cap tracker, MASTER-style)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from contracts.calendar import subtract_xnys_sessions
from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError, enforce_cpu_when_locked
from src.models.p5 import (
    COND_RAW_KEYS,
    P5Model,
    build_p5_batch_from_tables,
    extract_p5_features_at_time,
    load_p5_config,
    make_synthetic_p5_dataset,
    score_p5,
    train_p5,
    train_smoke,
)
from src.paths import CONFIGS_DIR
from tests.fake_data.loader import load_fake_tables


def _make_upstream_score_df(
    run_time: pd.Timestamp,
    model_id: str,
    output_name: str,
    asset_id: str,
    value: float,
    *,
    missing_flag: int = 0,
    fold_id: str = "wf_1",
    gap_sessions: int = 12,
) -> pd.DataFrame:
    tt = subtract_xnys_sessions(run_time, gap_sessions)
    df = pd.DataFrame(
        [
            {
                "run_time": run_time,
                "model_id": model_id,
                "output_name": output_name,
                "asset_id": asset_id,
                "value": float(value),
                "missing_flag": np.int8(missing_flag),
                "fold_id": fold_id,
                "trained_through": tt,
            }
        ],
        columns=list(SCORES_COLUMNS),
    )
    df["run_time"] = pd.to_datetime(df["run_time"], utc=True).astype("datetime64[ns, UTC]")
    df["trained_through"] = pd.to_datetime(df["trained_through"], utc=True).astype("datetime64[ns, UTC]")
    df["missing_flag"] = df["missing_flag"].astype(np.int8)
    return df


def test_config_and_wiring_contract() -> None:
    assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))
    expected_fat_caps = list(assets_cfg["fat_caps"])
    spec = WIRING_TABLE["P5"]

    cfg_default = load_p5_config(tiny=False)
    assert cfg_default["assets"]["fat_caps"] == expected_fat_caps
    assert len(expected_fat_caps) == 10
    assert spec.upstream_scores == ("P1", "P2", "P4")
    assert spec.output_names == ("fat_cap_score",)
    assert set(spec.raw_inputs) == {
        "fat_cap_candles",
        "sp500_change",
        "intl_changes",
        "commodity_changes",
        "volume",
        "earnings",
        "interest_rate_movement",
        "global_liquidity",
    }

    default_model = P5Model(tiny=False)
    assert isinstance(default_model, BaseV2Model)
    assert default_model.model_id == "P5"
    assert 50_000 <= default_model.n_parameters <= 1_000_000

    tiny_model = P5Model(tiny=True)
    assert tiny_model.n_parameters < default_model.n_parameters

    batch = make_synthetic_p5_dataset(n_samples=1, seed=7, config=load_p5_config(tiny=True))
    rt = pd.Timestamp("2025-02-03T21:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)

    # Extra upstream score (P3) rejected
    bad_scores = {
        **batch["score_inputs"],
        "P3": {"value": np.zeros((1, 1)), "missing_flag": np.ones((1, 1))},
    }
    with pytest.raises(ValueError, match="unexpected upstream score"):
        tiny_model.predict(
            run_time=rt,
            score_inputs=bad_scores,
            raw_inputs=batch["raw_inputs"],
            fold_id="wf_1",
            trained_through=tt,
        )

    # Missing required upstream score (P4) rejected
    incomplete_scores = {"P1": batch["score_inputs"]["P1"], "P2": batch["score_inputs"]["P2"]}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        tiny_model.predict(
            run_time=rt,
            score_inputs=incomplete_scores,
            raw_inputs=batch["raw_inputs"],
            fold_id="wf_1",
            trained_through=tt,
        )

    # Extra raw input (dollar_value) rejected
    bad_raw = {**batch["raw_inputs"], "dollar_value": np.zeros((1, 2), dtype=np.float32)}
    with pytest.raises(ValueError, match="unexpected raw input"):
        tiny_model.predict(
            run_time=rt,
            score_inputs=batch["score_inputs"],
            raw_inputs=bad_raw,
            fold_id="wf_1",
            trained_through=tt,
        )

    # Missing required raw input (global_liquidity) rejected
    incomplete_raw = {k: v for k, v in batch["raw_inputs"].items() if k != "global_liquidity"}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        tiny_model.predict(
            run_time=rt,
            score_inputs=batch["score_inputs"],
            raw_inputs=incomplete_raw,
            fold_id="wf_1",
            trained_through=tt,
        )

    # Wrong upstream dict tensor shapes rejected explicitly
    bad_p2 = {
        **batch["score_inputs"],
        "P2": {"value": np.zeros((1, 5), dtype=np.float32), "missing_flag": np.zeros((1, 5), dtype=np.float32)},
    }
    with pytest.raises(ValueError, match="P2 shape mismatch"):
        tiny_model.predict_tensor(score_inputs=bad_p2, raw_inputs=batch["raw_inputs"])

    bad_p4 = {
        **batch["score_inputs"],
        "P4": {"value": np.zeros((1, 3), dtype=np.float32), "missing_flag": np.zeros((1, 3), dtype=np.float32)},
    }
    with pytest.raises(ValueError, match="P4 shape mismatch"):
        tiny_model.predict_tensor(score_inputs=bad_p4, raw_inputs=batch["raw_inputs"])

    # Valid call returns exact SCORES_SCHEMA DataFrame with 10 rows
    df = tiny_model.predict(
        run_time=rt,
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
        fold_id="wf_1",
        trained_through=tt,
    )
    validate_scores(df, enforce_oof_gap=True, allow_live=False)
    assert list(df.columns) == list(SCORES_COLUMNS)
    assert len(df) == 10
    assert (df["model_id"] == "P5").all()
    assert (df["output_name"] == "fat_cap_score").all()
    assert list(df["asset_id"]) == expected_fat_caps
    assert (df["missing_flag"] == 0).all()


def test_memorizes_32_fake_examples_and_market_gate_mechanics() -> None:
    torch.manual_seed(123)
    cfg = load_p5_config(tiny=True)
    cfg["active_training"]["seed"] = 123
    batch = make_synthetic_p5_dataset(n_samples=32, seed=123, config=cfg, upstream_missing_prob=0.15)
    model = P5Model(config=cfg, tiny=True)

    metrics = model.fit_smoke(batch)
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.1
    assert metrics["train_r2"] > 0.90

    # Verify MASTER Market Gate, stock dynamic gate, and inter-stock cross-attention
    one = make_synthetic_p5_dataset(n_samples=1, seed=99, config=cfg)
    raw = one["raw_inputs"]
    cond_t = torch.as_tensor(np.concatenate([raw[k] for k in COND_RAW_KEYS], axis=-1), dtype=torch.float32)
    daily_t = torch.as_tensor(raw["fat_cap_candles"]["daily"], dtype=torch.float32)
    intra_t = torch.as_tensor(raw["fat_cap_candles"]["intraday_30m"], dtype=torch.float32)
    st_miss_t = torch.zeros(1, 10, dtype=torch.float32)
    p1_v = torch.zeros(1, 1)
    p1_f = torch.zeros(1, 1)
    p2_v = torch.zeros(1, 9)
    p2_f = torch.zeros(1, 9)
    p2_sv = torch.zeros(1, 1)
    p2_sf = torch.zeros(1, 1)
    p4_v = torch.zeros(1, 7)
    p4_f = torch.zeros(1, 7)

    model.network.eval()
    with torch.no_grad():
        scores_a, diag_a = model.network(
            daily=daily_t,
            intraday_30m=intra_t,
            stock_missing_flag=st_miss_t,
            p1_value=p1_v,
            p1_missing_flag=p1_f,
            p2_value=p2_v,
            p2_missing_flag=p2_f,
            p2_summary_value=p2_sv,
            p2_summary_missing_flag=p2_sf,
            p4_value=p4_v,
            p4_missing_flag=p4_f,
            cond_raw=cond_t,
            return_diagnostics=True,
        )
        # Gate sums equal feature dims (5 daily continuous, 2 intraday continuous)
        assert torch.allclose(diag_a["daily_feature_gate"].sum(dim=-1), torch.tensor([5.0]), atol=1e-5)
        assert torch.allclose(diag_a["intra_feature_gate"].sum(dim=-1), torch.tensor([2.0]), atol=1e-5)
        # Spatial cross-attention rows sum to 1
        assert torch.allclose(
            diag_a["spatial_attn"].sum(dim=-1),
            torch.ones_like(diag_a["spatial_attn"].sum(dim=-1)),
            atol=1e-5,
        )

        # Changing upstream P1/P2/P4 shifts both Market Gate weights and predictions
        scores_b, diag_b = model.network(
            daily=daily_t,
            intraday_30m=intra_t,
            stock_missing_flag=st_miss_t,
            p1_value=torch.full((1, 1), 3.0),
            p1_missing_flag=p1_f,
            p2_value=torch.full((1, 9), -2.5),
            p2_missing_flag=p2_f,
            p2_summary_value=torch.full((1, 1), -2.5),
            p2_summary_missing_flag=p2_sf,
            p4_value=torch.full((1, 7), 2.5),
            p4_missing_flag=p4_f,
            cond_raw=cond_t,
            return_diagnostics=True,
        )
        assert float((diag_a["daily_feature_gate"] - diag_b["daily_feature_gate"]).abs().max()) > 1e-4
        assert float((diag_a["stock_market_gate"] - diag_b["stock_market_gate"]).abs().max()) > 1e-4
        assert float((scores_a - scores_b).abs().max()) > 1e-3

        # Perturbing NVDA (index 0) candles must affect AMD (index 9) via inter-stock cross-attention
        daily_pert = daily_t.clone()
        daily_pert[:, 0, -5:, 0] += 5.0
        scores_pert = model.network(
            daily=daily_pert,
            intraday_30m=intra_t,
            stock_missing_flag=st_miss_t,
            p1_value=p1_v,
            p1_missing_flag=p1_f,
            p2_value=p2_v,
            p2_missing_flag=p2_f,
            p2_summary_value=p2_sv,
            p2_summary_missing_flag=p2_sf,
            p4_value=p4_v,
            p4_missing_flag=p4_f,
            cond_raw=cond_t,
        )
        assert float((scores_a[:, 9] - scores_pert[:, 9]).abs().item()) > 1e-5
        assert float((scores_a[:, 1:] - scores_pert[:, 1:]).abs().max().item()) > 1e-4

    # Verify learned missing parameters receive non-zero gradients when upstream branches are skipped
    model.network.train()
    model.network.zero_grad(set_to_none=True)
    preds = model.network(
        daily=daily_t,
        intraday_30m=intra_t,
        stock_missing_flag=st_miss_t,
        p1_value=torch.zeros(1, 1),
        p1_missing_flag=torch.ones(1, 1),
        p2_value=torch.zeros(1, 9),
        p2_missing_flag=torch.ones(1, 9),
        p2_summary_value=torch.zeros(1, 1),
        p2_summary_missing_flag=torch.ones(1, 1),
        p4_value=torch.zeros(1, 7),
        p4_missing_flag=torch.ones(1, 7),
        cond_raw=cond_t,
    )
    preds.mean().backward()
    for pname in (
        "p1_missing_value",
        "p2_missing_value",
        "p2_summary_missing_value",
        "p4_comm_missing_value",
        "p4_market_missing_value",
    ):
        grad = getattr(model.network, pname).grad
        assert grad is not None
        assert float(grad.abs().max().item()) > 0.0, f"Zero gradient on {pname}"


def test_missing_values_and_skipped_upstream_branches() -> None:
    cfg = load_p5_config(tiny=True)
    batch = make_synthetic_p5_dataset(n_samples=2, seed=21, config=cfg)
    model = P5Model(config=cfg, tiny=True)
    model.fit_smoke(make_synthetic_p5_dataset(n_samples=8, seed=22, config=cfg))

    # P1, P2, P4 invariance when missing_flag=1 regardless of garbage/NaN/Inf values
    base_scores = {
        "P1": {"value": np.zeros((2, 1), dtype=np.float32), "missing_flag": np.ones((2, 1), dtype=np.float32)},
        "P2": {
            "value": np.zeros((2, 9), dtype=np.float32),
            "missing_flag": np.ones((2, 9), dtype=np.float32),
            "summary_value": np.zeros((2, 1), dtype=np.float32),
            "summary_missing_flag": np.ones((2, 1), dtype=np.float32),
        },
        "P4": {"value": np.zeros((2, 7), dtype=np.float32), "missing_flag": np.ones((2, 7), dtype=np.float32)},
    }
    poison_scores = {
        "P1": {
            "value": np.asarray([[np.nan], [99999.0]], dtype=np.float32),
            "missing_flag": np.ones((2, 1), dtype=np.float32),
        },
        "P2": {
            "value": np.full((2, 9), 1e6, dtype=np.float32),
            "missing_flag": np.ones((2, 9), dtype=np.float32),
            "summary_value": np.asarray([[-np.inf], [99999.0]], dtype=np.float32),
            "summary_missing_flag": np.ones((2, 1), dtype=np.float32),
        },
        "P4": {
            "value": np.full((2, 7), np.nan, dtype=np.float32),
            "missing_flag": np.ones((2, 7), dtype=np.float32),
        },
    }
    out_base = model.predict_tensor(score_inputs=base_scores, raw_inputs=batch["raw_inputs"])
    out_poison = model.predict_tensor(score_inputs=poison_scores, raw_inputs=batch["raw_inputs"])
    assert np.isfinite(out_base).all()
    assert np.allclose(out_base, out_poison, atol=0.0, rtol=0.0)

    # None upstream inputs match missing_flag=1 identically
    out_none = model.predict_tensor(
        score_inputs={"P1": None, "P2": None, "P4": None},
        raw_inputs=batch["raw_inputs"],
    )
    assert np.allclose(out_base, out_none, atol=0.0, rtol=0.0)

    # Scattered NaN/Inf across candles & all 7 conditioning blocks produce finite outputs
    noisy_raw = {
        "fat_cap_candles": {k: v.copy() for k, v in batch["raw_inputs"]["fat_cap_candles"].items()},
        **{k: v.copy() for k, v in batch["raw_inputs"].items() if k != "fat_cap_candles"},
    }
    noisy_raw["fat_cap_candles"]["daily"][0, 1, 5, 2] = np.nan
    noisy_raw["fat_cap_candles"]["intraday_30m"][1, 3, 2, 0] = np.inf
    for k in COND_RAW_KEYS:
        noisy_raw[k][0, 0] = np.nan
        noisy_raw[k][1, 0] = -np.inf

    # Fully missing MU (index 8) is invariant to garbage candle values
    mu_idx = cfg["assets"]["fat_caps"].index("MU")
    noisy_raw["fat_cap_candles"]["stock_missing_flag"][:, mu_idx] = 1.0
    noisy_raw_a = {
        **noisy_raw,
        "fat_cap_candles": {k: v.copy() for k, v in noisy_raw["fat_cap_candles"].items()},
    }
    noisy_raw_b = {
        **noisy_raw,
        "fat_cap_candles": {k: v.copy() for k, v in noisy_raw["fat_cap_candles"].items()},
    }
    noisy_raw_a["fat_cap_candles"]["daily"][:, mu_idx, :, :5] = 0.0
    noisy_raw_b["fat_cap_candles"]["daily"][:, mu_idx, :, :5] = 1e6
    noisy_raw_b["fat_cap_candles"]["intraday_30m"][:, mu_idx, :, :2] = -1e6

    out_a = model.predict_tensor(score_inputs=base_scores, raw_inputs=noisy_raw_a)
    out_b = model.predict_tensor(score_inputs=base_scores, raw_inputs=noisy_raw_b)
    assert np.isfinite(out_a).all()
    assert np.allclose(out_a, out_b, atol=0.0, rtol=0.0)

    # Single-row DataFrame check: MU gets missing_flag=1, other 9 stay 0
    rt = pd.Timestamp("2025-02-03T21:00:00Z")
    single_raw = {
        "fat_cap_candles": {k: v[:1] for k, v in noisy_raw_b["fat_cap_candles"].items()},
        **{k: v[:1] for k, v in noisy_raw_b.items() if k != "fat_cap_candles"},
    }
    df_single = model.predict(
        run_time=rt,
        score_inputs={"P1": None, "P2": None, "P4": None},
        raw_inputs=single_raw,
        fold_id="live",
    )
    assert int(df_single.loc[df_single["asset_id"] == "MU", "missing_flag"].iloc[0]) == 1
    assert int((df_single.loc[df_single["asset_id"] != "MU", "missing_flag"] == 0).sum()) == 9

    # All 10 stocks missing -> all 10 rows have missing_flag=1 and stay finite
    all_miss_raw = {
        **single_raw,
        "fat_cap_candles": {
            **single_raw["fat_cap_candles"],
            "stock_missing_flag": np.ones((1, 10), dtype=np.float32),
        },
    }
    df_all_miss = model.predict(
        run_time=rt,
        score_inputs={"P1": None, "P2": None, "P4": None},
        raw_inputs=all_miss_raw,
        fold_id="live",
    )
    assert (df_all_miss["missing_flag"] == 1).all()
    assert np.isfinite(df_all_miss["value"].to_numpy()).all()

    # Real multi-asset P2 & P4 DataFrames: missing MCHI stays missing_flag=1, summary averages remaining 8
    good_p1 = _make_upstream_score_df(rt, "P1", "sp500_score", "SPY", 0.2, gap_sessions=12)
    p2_frames = [
        _make_upstream_score_df(
            rt,
            "P2",
            "intl_etf_score",
            etf,
            float(i) * 0.1,
            missing_flag=1 if etf == "MCHI" else 0,
            gap_sessions=12,
        )
        for i, etf in enumerate(cfg["assets"]["intl_etfs"])
    ]
    good_p2 = pd.concat(p2_frames, ignore_index=True)
    p4_frames = [
        _make_upstream_score_df(rt, "P4", "commodity_score", c, float(i) * 0.05, gap_sessions=12)
        for i, c in enumerate(cfg["assets"]["commodities"])
    ] + [
        _make_upstream_score_df(rt, "P4", "commodity_market_score", "COMMODITIES", 0.125, gap_sessions=12)
    ]
    good_p4 = pd.concat(p4_frames, ignore_index=True)

    p2_v, p2_f, p2_sv, p2_sf = model._extract_p2_arrays(
        good_p2, batch_size=1, run_times=[rt], enforce_oof_gap=True, allow_live=False
    )
    assert float(p2_f[0, 0]) == 1.0
    assert (p2_f[0, 1:] == 0.0).all()
    assert float(p2_sf[0, 0]) == 0.0
    assert np.isclose(float(p2_sv[0, 0]), float(np.mean(p2_v[0, 1:])), atol=1e-6)

    p4_v, p4_f = model._extract_p4_arrays(
        good_p4, batch_size=1, run_times=[rt], enforce_oof_gap=True, allow_live=False
    )
    assert (p4_f[0] == 0.0).all()
    assert np.isclose(float(p4_v[0, -1]), 0.125, atol=1e-6)

    # OOF purge gap violation on upstream P4 DataFrame must be rejected
    bad_p4 = _make_upstream_score_df(rt, "P4", "commodity_market_score", "COMMODITIES", 0.5, gap_sessions=3)
    with pytest.raises(ContractViolationError, match="purge gap"):
        model.predict(
            run_time=rt,
            score_inputs={"P1": good_p1, "P2": good_p2, "P4": bad_p4},
            raw_inputs=single_raw,
            fold_id="wf_1",
            trained_through=subtract_xnys_sessions(rt, 12),
        )


def test_save_and_reload_exact_match(tmp_path: Path) -> None:
    cfg = load_p5_config(tiny=True)
    train_batch = make_synthetic_p5_dataset(n_samples=16, seed=55, config=cfg)
    test_batch = make_synthetic_p5_dataset(n_samples=4, seed=56, config=cfg)
    model = P5Model(config=cfg, tiny=True)
    model.fit_smoke(train_batch)

    orig_preds = model.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )
    rt = pd.Timestamp("2025-03-03T21:00:00Z")
    single_sc = {k: {fk: fv[:1] for fk, fv in v.items()} for k, v in test_batch["score_inputs"].items()}
    single_raw = {
        "fat_cap_candles": {k: v[:1] for k, v in test_batch["raw_inputs"]["fat_cap_candles"].items()},
        **{k: v[:1] for k, v in test_batch["raw_inputs"].items() if k != "fat_cap_candles"},
    }
    orig_df = model.predict(
        run_time=rt,
        score_inputs=single_sc,
        raw_inputs=single_raw,
        fold_id="wf_1",
        trained_through=subtract_xnys_sessions(rt, 12),
    )

    # 1. Directory checkpoint
    dir_ckpt = model.save(tmp_path / "p5_dir")
    reloaded_dir = P5Model.load(dir_ckpt)
    dir_preds = reloaded_dir.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )
    dir_df = reloaded_dir.predict(
        run_time=rt,
        score_inputs=single_sc,
        raw_inputs=single_raw,
        fold_id="wf_1",
        trained_through=subtract_xnys_sessions(rt, 12),
    )
    assert np.allclose(orig_preds, dir_preds, atol=0.0, rtol=0.0)
    assert np.allclose(orig_df["value"].to_numpy(), dir_df["value"].to_numpy(), atol=0.0, rtol=0.0)

    # 2. Single .pt + .meta.json checkpoint
    pt_ckpt = model.save(tmp_path / "p5_ckpt.pt")
    reloaded_pt = P5Model.load(pt_ckpt)
    pt_preds = reloaded_pt.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )
    assert np.allclose(orig_preds, pt_preds, atol=0.0, rtol=0.0)


def test_fake_tables_pit_causality_and_smoke_and_lock(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series = tables["series"]
    scores = tables["scores"]
    cfg = load_p5_config(tiny=True)
    rt = pd.Timestamp(scores["run_time"].max()).tz_convert("UTC")

    # PIT causality: future known_time row and macro revision MUST NOT change extracted inputs
    sc_base, raw_base = extract_p5_features_at_time(
        run_time=rt,
        series=series,
        scores_df=scores,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    # fake_data placeholder P2 row has asset_id="SPY", so summary slot carries it while ETF slots stay missing=1
    assert (sc_base["P2"]["missing_flag"] == 1.0).all()
    assert float(sc_base["P2"]["summary_missing_flag"][0, 0]) == 0.0
    assert float(sc_base["P4"]["missing_flag"][0, -1]) == 0.0

    future_row = pd.DataFrame(
        [
            {
                "asset_id": "NVDA",
                "event_time": rt + pd.Timedelta(hours=1),
                "known_time": rt + pd.Timedelta(hours=2),
                "field": "close_1d",
                "value": 999999.0,
                "source": "poison_future",
            },
            {
                "asset_id": "MACRO",
                "event_time": rt - pd.Timedelta(days=5),
                "known_time": rt + pd.Timedelta(hours=1),
                "field": "global_liquidity",
                "value": -999999.0,
                "source": "poison_future_rev",
            },
        ]
    )
    # Earlier macro revision whose known_time IS <= rt (must still keep first-published!)
    macro_row = series.loc[
        (series["asset_id"] == "MACRO")
        & (series["field"] == "us_10y_yield")
        & (series["known_time"] <= rt)
    ].iloc[0]
    rev_row = pd.DataFrame(
        [
            {
                "asset_id": "MACRO",
                "event_time": macro_row["event_time"],
                "known_time": macro_row["known_time"] + pd.Timedelta(minutes=30),
                "field": "us_10y_yield",
                "value": 999.0,
                "source": "poison_revision",
            }
        ]
    )
    poisoned_series = pd.concat([series, future_row, rev_row], ignore_index=True)
    sc_pois, raw_pois = extract_p5_features_at_time(
        run_time=rt,
        series=poisoned_series,
        scores_df=scores,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    assert np.allclose(sc_base["P1"]["value"], sc_pois["P1"]["value"], atol=0.0, rtol=0.0)
    assert np.allclose(
        sc_base["P2"]["summary_value"], sc_pois["P2"]["summary_value"], atol=0.0, rtol=0.0
    )
    assert np.allclose(sc_base["P4"]["value"], sc_pois["P4"]["value"], atol=0.0, rtol=0.0)
    assert np.allclose(
        raw_base["fat_cap_candles"]["daily"],
        raw_pois["fat_cap_candles"]["daily"],
        atol=0.0,
        rtol=0.0,
    )
    for k in COND_RAW_KEYS:
        assert np.allclose(raw_base[k], raw_pois[k], atol=0.0, rtol=0.0)

    # Verify build_p5_batch_from_tables maps real Fat Cap labels properly when present
    syn_lbl = pd.DataFrame(
        [
            {
                "asset_id": sym,
                "run_time": rt,
                "label_name": "scaled_5d_excess_return",
                "value": float(idx) * 0.15 - 0.5,
                "label_end_time": rt + pd.Timedelta(days=7),
            }
            for idx, sym in enumerate(cfg["assets"]["fat_caps"])
        ]
    )
    syn_lbl["run_time"] = pd.to_datetime(syn_lbl["run_time"], utc=True).astype("datetime64[ns, UTC]")
    syn_lbl["label_end_time"] = pd.to_datetime(syn_lbl["label_end_time"], utc=True).astype("datetime64[ns, UTC]")
    lbl_batch = build_p5_batch_from_tables(
        run_times=[rt],
        series=series,
        scores=scores,
        labels=syn_lbl,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    expected_lbl = np.arange(10, dtype=np.float32) * 0.15 - 0.5
    assert np.allclose(lbl_batch["targets"][0], expected_lbl, atol=1e-6)

    # End-to-end CPU smoke run against tests/fake_data/
    smoke_res = train_smoke(n_samples=8, tiny=True, out_dir=tmp_path / "smoke_p5", use_fake_tables=True)
    assert smoke_res["device"] == "cpu"
    assert smoke_res["used_synthetic_targets_fallback"] is True
    assert smoke_res["metrics"]["final_loss"] < smoke_res["metrics"]["initial_loss"]

    # score_p5 Parquet output validation across multiple run_times
    rts = sorted(scores["run_time"].unique())[-3:]
    out_pq = tmp_path / "p5_scores.parquet"
    scored = score_p5(
        model=smoke_res["checkpoint"],
        run_times=rts,
        series=series,
        scores=scores,
        fold_id="wf_fake_1",
        trained_through=subtract_xnys_sessions(rts[0], 12),
        out_path=out_pq,
    )
    assert out_pq.is_file()
    roundtrip = read_parquet(out_pq, "scores")
    validate_scores(roundtrip, enforce_oof_gap=True, allow_live=False)
    assert len(scored) == 3 * 10
    for _, grp in roundtrip.groupby("run_time"):
        assert len(grp) == 10
        assert set(grp["asset_id"]) == set(cfg["assets"]["fat_caps"])

    # Hard training lock & GPU lock enforcement
    unsigned_gate = tmp_path / "unsigned_gate.json"
    unsigned_gate.write_text('{"signed_by": "", "signed_date": "", "datasets": {}}', encoding="utf-8")
    with pytest.raises(DataGateLockedError):
        train_p5(gate_path=unsigned_gate)
    with pytest.raises(DataGateLockedError):
        P5Model(tiny=True).fit(make_synthetic_p5_dataset(n_samples=2, config=cfg), gate_path=unsigned_gate)
    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda", gate_path=unsigned_gate)
