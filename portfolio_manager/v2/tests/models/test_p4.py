"""Comprehensive tests for Wave 1 Task M4 — Model P4 (Commodity tracker, TCN-MoE)."""

from __future__ import annotations

import logging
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
from src.models.p4 import (
    CausalConv1d,
    P4Model,
    build_p4_batch_from_tables,
    extract_p4_features_at_time,
    load_p4_config,
    make_synthetic_p4_dataset,
    score_p4,
    train_p4,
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
    expected_commodities = list(assets_cfg["commodities"].values())
    spec = WIRING_TABLE["P4"]

    cfg_default = load_p4_config(tiny=False)
    assert cfg_default["assets"]["commodities"] == expected_commodities
    assert spec.upstream_scores == ("P1", "P3")
    assert set(spec.output_names) == {"commodity_score", "commodity_market_score"}

    default_model = P4Model(tiny=False)
    assert isinstance(default_model, BaseV2Model)
    assert default_model.model_id == "P4"
    assert 50_000 <= default_model.n_parameters <= 1_000_000

    tiny_model = P4Model(tiny=True)
    assert tiny_model.n_parameters < default_model.n_parameters

    batch = make_synthetic_p4_dataset(n_samples=1, seed=7, config=load_p4_config(tiny=True))
    rt = pd.Timestamp("2025-02-03T21:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)

    # Extra upstream score rejected
    bad_scores = {**batch["score_inputs"], "P2": {"value": np.zeros((1, 1)), "missing_flag": np.ones((1, 1))}}
    with pytest.raises(ValueError, match="unexpected upstream score"):
        tiny_model.predict(run_time=rt, score_inputs=bad_scores, raw_inputs=batch["raw_inputs"], fold_id="wf_1", trained_through=tt)

    # Missing required upstream score rejected
    incomplete_scores = {"P1": batch["score_inputs"]["P1"]}
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        tiny_model.predict(run_time=rt, score_inputs=incomplete_scores, raw_inputs=batch["raw_inputs"], fold_id="wf_1", trained_through=tt)

    # Extra raw input (e.g., dollar_value is NOT in P4 wiring row) rejected
    bad_raw = {**batch["raw_inputs"], "dollar_value": np.zeros((1, 2), dtype=np.float32)}
    with pytest.raises(ValueError, match="unexpected raw input"):
        tiny_model.predict(run_time=rt, score_inputs=batch["score_inputs"], raw_inputs=bad_raw, fold_id="wf_1", trained_through=tt)

    # Valid call produces exact SCORES_SCHEMA DataFrame: 6 commodities + 1 COMMODITIES mean
    df = tiny_model.predict(
        run_time=rt,
        score_inputs=batch["score_inputs"],
        raw_inputs=batch["raw_inputs"],
        fold_id="wf_1",
        trained_through=tt,
    )
    validate_scores(df, enforce_oof_gap=True, allow_live=False)
    assert list(df.columns) == list(SCORES_COLUMNS)
    assert len(df) == 7

    comm_df = df.loc[df["output_name"] == "commodity_score"]
    mkt_df = df.loc[df["output_name"] == "commodity_market_score"]
    assert list(comm_df["asset_id"]) == expected_commodities
    assert list(mkt_df["asset_id"]) == ["COMMODITIES"]
    assert np.isclose(
        float(mkt_df["value"].iloc[0]),
        float(comm_df["value"].mean()),
        atol=1e-12,
        rtol=0.0,
    )
    assert (df["missing_flag"] == 0).all()

    # Optional sparse top-k MoE mode
    sparse_cfg = load_p4_config(tiny=True)
    sparse_cfg["active_architecture"]["top_k"] = 2
    sparse_model = P4Model(config=sparse_cfg)
    with torch.no_grad():
        raw_in = batch["raw_inputs"]
        cond_t = torch.as_tensor(
            np.concatenate(
                [raw_in[k] for k in ("sp500_change", "crypto_changes", "intl_changes", "volume", "earnings", "interest_rate_movement", "global_liquidity")],
                axis=-1,
            ),
            dtype=torch.float32,
        )
        _, gw = sparse_model.network(
            daily=torch.as_tensor(raw_in["commodity_candles"]["daily"], dtype=torch.float32),
            intraday_30m=torch.as_tensor(raw_in["commodity_candles"]["intraday_30m"], dtype=torch.float32),
            commodity_missing_flag=torch.as_tensor(raw_in["commodity_candles"]["commodity_missing_flag"], dtype=torch.float32),
            p1_value=torch.as_tensor(batch["score_inputs"]["P1"]["value"], dtype=torch.float32),
            p1_missing_flag=torch.as_tensor(batch["score_inputs"]["P1"]["missing_flag"], dtype=torch.float32),
            p3_value=torch.as_tensor(batch["score_inputs"]["P3"]["value"], dtype=torch.float32),
            p3_missing_flag=torch.as_tensor(batch["score_inputs"]["P3"]["missing_flag"], dtype=torch.float32),
            cond_raw=cond_t,
            return_gate=True,
        )
    assert torch.allclose(gw.sum(dim=-1), torch.ones(1, 6), atol=1e-6)
    assert ((gw > 0).sum(dim=-1) <= 2).all()


def test_memorizes_32_fake_examples_and_moe_usage_logging(caplog: pytest.LogCaptureFixture) -> None:
    cfg = load_p4_config(tiny=True)
    cfg["active_training"]["epochs"] = 55
    cfg["active_training"]["learning_rate"] = 1.2e-2
    batch = make_synthetic_p4_dataset(n_samples=32, seed=123, config=cfg, upstream_missing_prob=0.15)
    model = P4Model(config=cfg, tiny=True)

    with caplog.at_level(logging.INFO, logger="src.models.p4.model"):
        metrics = model.fit_smoke(batch)

    assert metrics["final_loss"] < metrics["initial_loss"] * 0.1
    assert metrics["train_r2"] > 0.90
    assert metrics["load_balance_loss"] >= 1.0 - 1e-4
    assert any("P4 expert usage" in rec.message for rec in caplog.records)

    usage = model.expert_usage_stats()
    assert usage["total_tokens"] > 0
    assert len(usage["mean_gate_prob"]) == cfg["active_architecture"]["n_experts"]
    assert np.isclose(sum(usage["mean_gate_prob"]), 1.0, atol=1e-6)
    assert np.isclose(sum(usage["top1_fraction"]), 1.0, atol=1e-6)
    assert set(usage["per_commodity_gate_prob"].keys()) == set(cfg["assets"]["commodities"])
    assert 0.0 < usage["normalized_entropy"] <= 1.0 + 1e-6
    assert 1.0 - 1e-5 <= usage["effective_experts"] <= cfg["active_architecture"]["n_experts"] + 1e-5

    # Verify commodity identity embedding influences gating when candles are identical across commodities
    model.reset_expert_usage()
    one = make_synthetic_p4_dataset(n_samples=1, seed=99, config=cfg)
    raw = one["raw_inputs"]
    d_same = np.repeat(raw["commodity_candles"]["daily"][:, :1], 6, axis=1)
    i_same = np.repeat(raw["commodity_candles"]["intraday_30m"][:, :1], 6, axis=1)
    cond_t = torch.as_tensor(
        np.concatenate(
            [raw[k] for k in ("sp500_change", "crypto_changes", "intl_changes", "volume", "earnings", "interest_rate_movement", "global_liquidity")],
            axis=-1,
        ),
        dtype=torch.float32,
    )
    model.network.eval()
    with torch.no_grad():
        _, gw = model.network(
            daily=torch.as_tensor(d_same, dtype=torch.float32),
            intraday_30m=torch.as_tensor(i_same, dtype=torch.float32),
            commodity_missing_flag=torch.zeros(1, 6, dtype=torch.float32),
            p1_value=torch.zeros(1, 1),
            p1_missing_flag=torch.zeros(1, 1),
            p3_value=torch.zeros(1, 1),
            p3_missing_flag=torch.zeros(1, 1),
            cond_raw=cond_t,
            return_gate=True,
        )
    assert float((gw[0].max(dim=0).values - gw[0].min(dim=0).values).max()) > 1e-4

    # Verify collapse detection triggers when one expert dominates
    collapse_model = P4Model(config=cfg, tiny=True)
    with torch.no_grad():
        collapse_model.network.gate[-1].weight.zero_()
        bias = torch.full((collapse_model.network.n_experts,), -50.0)
        bias[0] = 50.0
        collapse_model.network.gate[-1].bias.copy_(bias)
    collapse_model.reset_expert_usage()
    collapse_model.predict_tensor(
        score_inputs=one["score_inputs"],
        raw_inputs=one["raw_inputs"],
        track_usage=True,
    )
    c_stats = collapse_model.expert_usage_stats()
    assert c_stats["is_collapsed"] is True
    assert c_stats["max_expert_share"] > 0.99

    # Verify learned missing values for skipped P1 & P3 receive gradients
    model.network.train()
    model.network.zero_grad(set_to_none=True)
    preds = model.network(
        daily=torch.as_tensor(raw["commodity_candles"]["daily"], dtype=torch.float32),
        intraday_30m=torch.as_tensor(raw["commodity_candles"]["intraday_30m"], dtype=torch.float32),
        commodity_missing_flag=torch.zeros(1, 6, dtype=torch.float32),
        p1_value=torch.zeros(1, 1),
        p1_missing_flag=torch.ones(1, 1),
        p3_value=torch.zeros(1, 1),
        p3_missing_flag=torch.ones(1, 1),
        cond_raw=cond_t,
        track_usage=False,
    )
    preds.mean().backward()
    assert model.network.p1_missing_value.grad is not None
    assert model.network.p3_missing_value.grad is not None
    assert float(model.network.p1_missing_value.grad.abs().item()) > 0.0
    assert float(model.network.p3_missing_value.grad.abs().item()) > 0.0

    # Verify CausalConv1d never leaks future timesteps
    conv = CausalConv1d(in_channels=2, out_channels=4, kernel_size=3, dilation=2)
    conv.eval()
    x1 = torch.randn(1, 2, 16)
    x2 = x1.clone()
    x2[:, :, 10:] += 100.0
    with torch.no_grad():
        y1 = conv(x1)
        y2 = conv(x2)
    assert torch.allclose(y1[:, :, :10], y2[:, :, :10], atol=0.0, rtol=0.0)


def test_missing_values_and_skipped_upstream_branches() -> None:
    cfg = load_p4_config(tiny=True)
    batch = make_synthetic_p4_dataset(n_samples=2, seed=21, config=cfg)
    model = P4Model(config=cfg, tiny=True)
    model.fit_smoke(make_synthetic_p4_dataset(n_samples=8, seed=22, config=cfg))

    # P1 and P3 invariance when missing_flag=1 regardless of garbage values
    base_scores = {
        "P1": {"value": np.zeros((2, 1), dtype=np.float32), "missing_flag": np.ones((2, 1), dtype=np.float32)},
        "P3": {"value": np.zeros((2, 1), dtype=np.float32), "missing_flag": np.ones((2, 1), dtype=np.float32)},
    }
    poison_scores = {
        "P1": {"value": np.asarray([[np.nan], [99999.0]], dtype=np.float32), "missing_flag": np.ones((2, 1), dtype=np.float32)},
        "P3": {"value": np.asarray([[-np.inf], [-99999.0]], dtype=np.float32), "missing_flag": np.ones((2, 1), dtype=np.float32)},
    }
    out_base = model.predict_tensor(score_inputs=base_scores, raw_inputs=batch["raw_inputs"])
    out_poison = model.predict_tensor(score_inputs=poison_scores, raw_inputs=batch["raw_inputs"])
    assert np.isfinite(out_base).all()
    assert np.allclose(out_base, out_poison, atol=0.0, rtol=0.0)

    # None upstream inputs also work cleanly and match missing_flag=1
    out_none = model.predict_tensor(score_inputs={"P1": None, "P3": None}, raw_inputs=batch["raw_inputs"])
    assert np.allclose(out_base, out_none, atol=0.0, rtol=0.0)

    # Scattered NaN/Inf across candles & all raw conditioning blocks produce finite outputs
    noisy_raw = {
        "commodity_candles": {
            "daily": batch["raw_inputs"]["commodity_candles"]["daily"].copy(),
            "intraday_30m": batch["raw_inputs"]["commodity_candles"]["intraday_30m"].copy(),
            "commodity_missing_flag": batch["raw_inputs"]["commodity_candles"]["commodity_missing_flag"].copy(),
        },
        **{
            k: v.copy()
            for k, v in batch["raw_inputs"].items()
            if k != "commodity_candles"
        },
    }
    noisy_raw["commodity_candles"]["daily"][0, 1, 5, 2] = np.nan
    noisy_raw["commodity_candles"]["intraday_30m"][1, 3, 2, 0] = np.inf
    for k in noisy_raw:
        if k != "commodity_candles":
            noisy_raw[k][0, 0] = np.nan
            noisy_raw[k][1, 0] = -np.inf

    # Fully missing COFFEE (index 4) invariant to garbage candle values
    coffee_idx = cfg["assets"]["commodities"].index("COFFEE")
    noisy_raw["commodity_candles"]["commodity_missing_flag"][:, coffee_idx] = 1.0
    noisy_raw_a = {
        **noisy_raw,
        "commodity_candles": {k: v.copy() for k, v in noisy_raw["commodity_candles"].items()},
    }
    noisy_raw_b = {
        **noisy_raw,
        "commodity_candles": {k: v.copy() for k, v in noisy_raw["commodity_candles"].items()},
    }
    noisy_raw_a["commodity_candles"]["daily"][:, coffee_idx, :, :5] = 0.0
    noisy_raw_b["commodity_candles"]["daily"][:, coffee_idx, :, :5] = 1e6
    noisy_raw_b["commodity_candles"]["intraday_30m"][:, coffee_idx, :, :2] = -1e6

    out_a = model.predict_tensor(score_inputs=base_scores, raw_inputs=noisy_raw_a)
    out_b = model.predict_tensor(score_inputs=base_scores, raw_inputs=noisy_raw_b)
    assert np.isfinite(out_a).all()
    assert np.allclose(out_a, out_b, atol=0.0, rtol=0.0)

    # Single-row DataFrame check: COFFEE gets missing_flag=1, COMMODITIES remains 0
    rt = pd.Timestamp("2025-02-03T21:00:00Z")
    single_raw = {
        "commodity_candles": {k: v[:1] for k, v in noisy_raw_b["commodity_candles"].items()},
        **{k: v[:1] for k, v in noisy_raw_b.items() if k != "commodity_candles"},
    }
    df_single = model.predict(
        run_time=rt,
        score_inputs={"P1": None, "P3": None},
        raw_inputs=single_raw,
        fold_id="live",
    )
    assert int(df_single.loc[df_single["asset_id"] == "COFFEE", "missing_flag"].iloc[0]) == 1
    assert int(df_single.loc[df_single["asset_id"] == "COMMODITIES", "missing_flag"].iloc[0]) == 0
    assert np.isclose(
        float(df_single.loc[df_single["output_name"] == "commodity_market_score", "value"].iloc[0]),
        float(df_single.loc[df_single["output_name"] == "commodity_score", "value"].mean()),
        atol=1e-12,
    )

    # All 6 commodities missing -> COMMODITIES row has missing_flag=1 and stays finite
    all_miss_raw = {
        **single_raw,
        "commodity_candles": {
            **single_raw["commodity_candles"],
            "commodity_missing_flag": np.ones((1, 6), dtype=np.float32),
        },
    }
    df_all_miss = model.predict(
        run_time=rt,
        score_inputs={"P1": None, "P3": None},
        raw_inputs=all_miss_raw,
        fold_id="live",
    )
    assert (df_all_miss["missing_flag"] == 1).all()
    assert np.isfinite(df_all_miss["value"].to_numpy()).all()

    # OOF purge gap violation on upstream P3 DataFrame must be rejected
    bad_p3 = _make_upstream_score_df(rt, "P3", "crypto_market_score", "BTC/USD", 0.5, gap_sessions=3)
    good_p1 = _make_upstream_score_df(rt, "P1", "sp500_score", "SPY", 0.2, gap_sessions=12)
    with pytest.raises(ContractViolationError, match="purge gap"):
        model.predict(
            run_time=rt,
            score_inputs={"P1": good_p1, "P3": bad_p3},
            raw_inputs=single_raw,
            fold_id="wf_1",
            trained_through=subtract_xnys_sessions(rt, 12),
        )


def test_save_and_reload_exact_match(tmp_path: Path) -> None:
    cfg = load_p4_config(tiny=True)
    train_batch = make_synthetic_p4_dataset(n_samples=16, seed=55, config=cfg)
    test_batch = make_synthetic_p4_dataset(n_samples=4, seed=56, config=cfg)
    model = P4Model(config=cfg, tiny=True)
    model.fit_smoke(train_batch)

    orig_preds = model.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )
    rt = pd.Timestamp("2025-03-03T21:00:00Z")
    single_sc = {k: {fk: fv[:1] for fk, fv in v.items()} for k, v in test_batch["score_inputs"].items()}
    single_raw = {
        "commodity_candles": {k: v[:1] for k, v in test_batch["raw_inputs"]["commodity_candles"].items()},
        **{k: v[:1] for k, v in test_batch["raw_inputs"].items() if k != "commodity_candles"},
    }
    orig_df = model.predict(
        run_time=rt,
        score_inputs=single_sc,
        raw_inputs=single_raw,
        fold_id="wf_1",
        trained_through=subtract_xnys_sessions(rt, 12),
    )

    # 1. Directory checkpoint
    dir_ckpt = model.save(tmp_path / "p4_dir")
    reloaded_dir = P4Model.load(dir_ckpt)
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
    assert reloaded_dir.expert_usage_stats()["total_tokens"] > 0

    # 2. Single .pt + .meta.json checkpoint
    pt_ckpt = model.save(tmp_path / "p4_ckpt.pt")
    reloaded_pt = P4Model.load(pt_ckpt)
    pt_preds = reloaded_pt.predict_tensor(
        score_inputs=test_batch["score_inputs"],
        raw_inputs=test_batch["raw_inputs"],
    )
    assert np.allclose(orig_preds, pt_preds, atol=0.0, rtol=0.0)


def test_fake_tables_pit_causality_and_smoke_and_lock(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series = tables["series"]
    scores = tables["scores"]
    cfg = load_p4_config(tiny=True)
    rt = pd.Timestamp(scores["run_time"].max()).tz_convert("UTC")

    # PIT causality: future known_time row and macro revision MUST NOT change extracted inputs
    sc_base, raw_base = extract_p4_features_at_time(
        run_time=rt,
        series=series,
        scores_df=scores,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    future_row = pd.DataFrame(
        [
            {
                "asset_id": "XAUUSD",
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
    # Also test an earlier macro revision whose known_time IS <= rt (must still keep first-published!)
    macro_row = series.loc[(series["asset_id"] == "MACRO") & (series["field"] == "us_10y_yield") & (series["known_time"] <= rt)].iloc[0]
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
    sc_pois, raw_pois = extract_p4_features_at_time(
        run_time=rt,
        series=poisoned_series,
        scores_df=scores,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    assert np.allclose(sc_base["P1"]["value"], sc_pois["P1"]["value"], atol=0.0, rtol=0.0)
    assert np.allclose(sc_base["P3"]["value"], sc_pois["P3"]["value"], atol=0.0, rtol=0.0)
    assert np.allclose(
        raw_base["commodity_candles"]["daily"], raw_pois["commodity_candles"]["daily"], atol=0.0, rtol=0.0
    )
    for k in ("sp500_change", "crypto_changes", "intl_changes", "volume", "earnings", "interest_rate_movement", "global_liquidity"):
        assert np.allclose(raw_base[k], raw_pois[k], atol=0.0, rtol=0.0)

    # Verify build_p4_batch_from_tables maps real commodity labels properly when present
    syn_lbl = pd.DataFrame(
        [
            {
                "asset_id": comm,
                "run_time": rt,
                "label_name": "scaled_5d_return",
                "value": float(idx) * 0.25,
                "label_end_time": rt + pd.Timedelta(days=7),
            }
            for idx, comm in enumerate(cfg["assets"]["commodities"])
        ]
    )
    syn_lbl["run_time"] = pd.to_datetime(syn_lbl["run_time"], utc=True).astype("datetime64[ns, UTC]")
    syn_lbl["label_end_time"] = pd.to_datetime(syn_lbl["label_end_time"], utc=True).astype("datetime64[ns, UTC]")
    lbl_batch = build_p4_batch_from_tables(
        run_times=[rt],
        series=series,
        scores=scores,
        labels=syn_lbl,
        config=cfg,
        enforce_oof_gap=True,
        allow_live=False,
    )
    assert np.allclose(lbl_batch["targets"][0], np.arange(6, dtype=np.float32) * 0.25, atol=1e-6)

    # End-to-end CPU smoke run against tests/fake_data/
    smoke_res = train_smoke(n_samples=8, tiny=True, out_dir=tmp_path / "smoke_p4", use_fake_tables=True)
    assert smoke_res["device"] == "cpu"
    assert smoke_res["used_synthetic_targets_fallback"] is True
    assert smoke_res["metrics"]["final_loss"] < smoke_res["metrics"]["initial_loss"]
    assert smoke_res["expert_usage"]["total_tokens"] > 0

    # score_p4 Parquet output validation across multiple run_times
    rts = sorted(scores["run_time"].unique())[-3:]
    out_pq = tmp_path / "p4_scores.parquet"
    scored = score_p4(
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
    assert len(scored) == 3 * 7
    for single_rt, grp in roundtrip.groupby("run_time"):
        c_mean = float(grp.loc[grp["output_name"] == "commodity_score", "value"].mean())
        m_val = float(grp.loc[grp["output_name"] == "commodity_market_score", "value"].iloc[0])
        assert np.isclose(m_val, c_mean, atol=1e-12), f"Market score mismatch at {single_rt}"

    # Hard training lock & GPU lock enforcement
    unsigned_gate = tmp_path / "unsigned_gate.json"
    unsigned_gate.write_text('{"signed_by": "", "signed_date": "", "datasets": {}}', encoding="utf-8")
    with pytest.raises(DataGateLockedError):
        train_p4(gate_path=unsigned_gate)
    with pytest.raises(DataGateLockedError):
        P4Model(tiny=True).fit(make_synthetic_p4_dataset(n_samples=2, config=cfg), gate_path=unsigned_gate)
    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda", gate_path=unsigned_gate)
