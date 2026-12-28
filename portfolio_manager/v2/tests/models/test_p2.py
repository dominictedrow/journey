"""Tests for Wave 1 Task M2 — Model P2 (International tracker: GRU + GATv2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from contracts.calendar import add_xnys_sessions, subtract_xnys_sessions
from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError, enforce_cpu_when_locked
from src.models.p2 import (
    P2Model,
    build_p2_batch_from_tables,
    extract_p2_features_at_time,
    load_p2_config,
    make_synthetic_p2_dataset,
    score_p2,
    train_p2,
    train_smoke,
)
from src.paths import CONFIGS_DIR
from tests.fake_data.loader import load_fake_tables


def _single_sample(batch: dict, idx: int = 0) -> tuple[dict, dict]:
    score_inputs = {
        "P1": {
            "value": batch["score_inputs"]["P1"]["value"][idx : idx + 1].copy(),
            "missing_flag": batch["score_inputs"]["P1"]["missing_flag"][idx : idx + 1].copy(),
        }
    }
    raw_inputs = {
        "intl_etf_candles": {
            "daily": batch["raw_inputs"]["intl_etf_candles"]["daily"][idx : idx + 1].copy(),
            "intraday_30m": batch["raw_inputs"]["intl_etf_candles"]["intraday_30m"][idx : idx + 1].copy(),
            "etf_missing_flag": batch["raw_inputs"]["intl_etf_candles"]["etf_missing_flag"][
                idx : idx + 1
            ].copy(),
        }
    }
    for key in (
        "sp500_change",
        "commodity_changes",
        "crypto_changes",
        "volume",
        "earnings",
        "interest_rate_movement",
        "global_liquidity",
    ):
        raw_inputs[key] = batch["raw_inputs"][key][idx : idx + 1].copy()
    return score_inputs, raw_inputs


def _make_p1_df(
    run_time: pd.Timestamp,
    value: float = 0.25,
    missing_flag: int = 0,
    fold_id: str = "wf_fake_1",
    gap_sessions: int = 12,
) -> pd.DataFrame:
    tt = subtract_xnys_sessions(run_time, gap_sessions)
    return pd.DataFrame(
        [
            {
                "run_time": run_time,
                "model_id": "P1",
                "output_name": "sp500_score",
                "asset_id": "SPY",
                "value": float(value),
                "missing_flag": np.int8(missing_flag),
                "fold_id": fold_id,
                "trained_through": tt,
            }
        ]
    )


def test_config_and_wiring_contract() -> None:
    cfg = load_p2_config(tiny=False)
    assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))
    expected_etfs = list(assets_cfg["international_etfs"].values())
    assert cfg["assets"]["intl_etfs"] == expected_etfs
    assert len(expected_etfs) == 9
    assert cfg["sequence"]["daily_len"] == 60
    assert cfg["sequence"]["intraday_30m_len"] == 26
    assert cfg["output_name"] == "intl_etf_score"

    model = P2Model(config=cfg, tiny=False)
    assert isinstance(model, BaseV2Model)
    assert model.model_id == "P2"
    assert model.spec == WIRING_TABLE["P2"]
    assert set(cfg["conditioning"]["dims"].keys()) | {"intl_etf_candles"} == set(
        WIRING_TABLE["P2"].raw_inputs
    )

    # Default model parameter count within target 50k - 1M range
    assert 50_000 <= model.n_parameters <= 1_000_000

    # Strict wiring rejections
    batch = make_synthetic_p2_dataset(n_samples=2, config=cfg)
    sc, raw = _single_sample(batch, 0)
    rt = batch["run_times"][0]

    bad_sc = dict(sc, P3={"value": np.zeros((1, 1)), "missing_flag": np.zeros((1, 1))})
    with pytest.raises(ValueError, match="unexpected upstream score"):
        model.predict(run_time=rt, score_inputs=bad_sc, raw_inputs=raw)

    bad_raw = dict(raw, filtered_articles=np.zeros((1, 4)))
    with pytest.raises(ValueError, match="unexpected raw input"):
        model.predict(run_time=rt, score_inputs=sc, raw_inputs=bad_raw)

    missing_raw = dict(raw)
    del missing_raw["global_liquidity"]
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs=sc, raw_inputs=missing_raw)

    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs={}, raw_inputs=raw)

    # Valid call returns exact SCORES_SCHEMA DataFrame with 9 country ETF rows
    df_out = model.predict(run_time=rt, score_inputs=sc, raw_inputs=raw, fold_id="live")
    assert tuple(df_out.columns) == SCORES_COLUMNS
    assert len(df_out) == 9
    assert list(df_out["asset_id"]) == expected_etfs
    assert (df_out["model_id"] == "P2").all()
    assert (df_out["output_name"] == "intl_etf_score").all()
    assert (df_out["missing_flag"] == 0).all()
    assert np.isfinite(df_out["value"].to_numpy()).all()
    validate_scores(df_out, enforce_oof_gap=True, allow_live=True)


def test_memorizes_32_fake_examples_and_gat_couples_countries() -> None:
    cfg = load_p2_config(tiny=True)
    batch = make_synthetic_p2_dataset(n_samples=32, seed=7, config=cfg, p1_missing_prob=0.15)
    model = P2Model(config=cfg, tiny=True)

    metrics = model.fit_smoke(batch)
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.15
    assert metrics["train_r2"] > 0.85

    # Verify GAT attention weights shape, normalization, and cross-country coupling
    sc, raw = _single_sample(batch, 0)
    scaled = model.scaler.transform_raw_inputs(raw)  # type: ignore[union-attr]
    cond_np = np.concatenate(
        [
            scaled[k]
            for k in (
                "sp500_change",
                "commodity_changes",
                "crypto_changes",
                "volume",
                "earnings",
                "interest_rate_movement",
                "global_liquidity",
            )
        ],
        axis=-1,
    )
    model.network.eval()
    with torch.no_grad():
        preds_a, attns = model.network(
            daily=torch.as_tensor(scaled["intl_etf_candles"]["daily"]),
            intraday_30m=torch.as_tensor(scaled["intl_etf_candles"]["intraday_30m"]),
            etf_missing_flag=torch.as_tensor(scaled["intl_etf_candles"]["etf_missing_flag"]),
            p1_value=torch.as_tensor(sc["P1"]["value"]),
            p1_missing_flag=torch.as_tensor(sc["P1"]["missing_flag"]),
            cond_raw=torch.as_tensor(cond_np),
            return_attn=True,
        )
    assert preds_a.shape == (1, 9)
    assert len(attns) == cfg["active_architecture"]["n_gat_layers"]
    assert attns[0].shape == (1, cfg["active_architecture"]["n_heads"], 9, 9)
    row_sums = attns[0].sum(dim=-1).numpy()
    assert np.allclose(row_sums, 1.0, atol=1e-5)

    # Perturb only China (index 0) and confirm another country (e.g., Taiwan index 8) changes via GAT
    raw_perturbed = {
        **raw,
        "intl_etf_candles": {
            "daily": raw["intl_etf_candles"]["daily"].copy(),
            "intraday_30m": raw["intl_etf_candles"]["intraday_30m"].copy(),
            "etf_missing_flag": raw["intl_etf_candles"]["etf_missing_flag"].copy(),
        },
    }
    raw_perturbed["intl_etf_candles"]["daily"][0, 0, -5:, 0] += 3.0
    out_orig = model.predict_tensor(score_inputs=sc, raw_inputs=raw)
    out_pert = model.predict_tensor(score_inputs=sc, raw_inputs=raw_perturbed)
    assert not np.allclose(out_orig[0, 8], out_pert[0, 8])

    # Confirm learned p1_missing_value receives non-zero gradient when P1 missing_flag=1
    model.network.zero_grad(set_to_none=True)
    loss_in = model.network(
        daily=torch.as_tensor(scaled["intl_etf_candles"]["daily"]),
        intraday_30m=torch.as_tensor(scaled["intl_etf_candles"]["intraday_30m"]),
        etf_missing_flag=torch.as_tensor(scaled["intl_etf_candles"]["etf_missing_flag"]),
        p1_value=torch.tensor([[999.0]]),
        p1_missing_flag=torch.tensor([[1.0]]),
        cond_raw=torch.as_tensor(cond_np),
    )
    loss_in.sum().backward()
    assert model.network.p1_missing_value.grad is not None
    assert float(model.network.p1_missing_value.grad.abs().item()) > 0.0


def test_missing_values_and_skipped_p1_branch() -> None:
    cfg = load_p2_config(tiny=True)
    batch = make_synthetic_p2_dataset(n_samples=8, seed=11, config=cfg)
    model = P2Model(config=cfg, tiny=True)
    model.fit_smoke(batch)

    sc, raw = _single_sample(batch, 0)
    assert model.trained_through is not None
    rt = add_xnys_sessions(model.trained_through, 12)

    # P1 skipped via missing_flag=1: output must be invariant to garbage/NaN P1 value
    p1_skip_a = _make_p1_df(rt, value=-100.0, missing_flag=1)
    p1_skip_b = _make_p1_df(rt, value=12345.0, missing_flag=1)
    out_a = model.predict(run_time=rt, score_inputs={"P1": p1_skip_a}, raw_inputs=raw, fold_id="wf_1")
    out_b = model.predict(run_time=rt, score_inputs={"P1": p1_skip_b}, raw_inputs=raw, fold_id="wf_1")
    assert np.allclose(out_a["value"].to_numpy(), out_b["value"].to_numpy(), atol=0.0, rtol=0.0)
    assert np.isfinite(out_a["value"].to_numpy()).all()

    # P1 skipped via None, empty DataFrame, or NaN/Inf tensor dict
    out_none = model.predict(run_time=rt, score_inputs={"P1": None}, raw_inputs=raw)
    out_empty = model.predict(run_time=rt, score_inputs={"P1": pd.DataFrame()}, raw_inputs=raw)
    out_nan_p1 = model.predict(
        run_time=rt,
        score_inputs={"P1": {"value": np.array([[np.nan]]), "missing_flag": np.array([[0.0]])}},
        raw_inputs=raw,
    )
    for df in (out_none, out_empty, out_nan_p1):
        assert len(df) == 9
        assert np.isfinite(df["value"].to_numpy()).all()
    assert np.allclose(out_none["value"].to_numpy(), out_nan_p1["value"].to_numpy(), atol=0.0, rtol=0.0)

    # Scatter NaN/Inf across candles & conditioning blocks + mark ETF index 3 (EWU) fully missing
    dirty_raw = {
        k: (v.copy() if isinstance(v, np.ndarray) else {sk: sv.copy() for sk, sv in v.items()})
        for k, v in raw.items()
    }
    dirty_raw["intl_etf_candles"]["daily"][0, 3, :, :-1] = np.nan
    dirty_raw["intl_etf_candles"]["daily"][0, 3, :, -1] = 1.0
    dirty_raw["intl_etf_candles"]["intraday_30m"][0, 3, :, :-1] = np.inf
    dirty_raw["intl_etf_candles"]["intraday_30m"][0, 3, :, -1] = 1.0
    dirty_raw["intl_etf_candles"]["etf_missing_flag"][0, 3] = 1.0
    dirty_raw["intl_etf_candles"]["daily"][0, 0, 10:15, 0] = np.nan
    dirty_raw["sp500_change"][0, 0] = np.nan
    dirty_raw["commodity_changes"][0, 2] = np.inf
    dirty_raw["crypto_changes"][0, 1] = -np.inf
    dirty_raw["volume"][0, 0] = np.nan
    dirty_raw["earnings"][0, :] = np.nan
    dirty_raw["interest_rate_movement"][0, 4] = np.nan
    dirty_raw["global_liquidity"][0, 0] = np.nan

    out_dirty = model.predict(run_time=rt, score_inputs={"P1": p1_skip_a}, raw_inputs=dirty_raw)
    assert len(out_dirty) == 9
    assert np.isfinite(out_dirty["value"].to_numpy()).all()
    assert int(out_dirty.loc[out_dirty["asset_id"] == "EWU", "missing_flag"].iloc[0]) == 1
    assert int(out_dirty.loc[out_dirty["asset_id"] != "EWU", "missing_flag"].sum()) == 0

    # OOF purge gap violation on upstream P1 must be rejected when scoring OOF fold
    bad_p1 = _make_p1_df(rt, value=0.5, missing_flag=0, fold_id="wf_1", gap_sessions=3)
    with pytest.raises(ContractViolationError, match="purge gap"):
        model.predict(run_time=rt, score_inputs={"P1": bad_p1}, raw_inputs=raw, fold_id="wf_1")


def test_save_and_reload_exact_match(tmp_path: Path) -> None:
    cfg = load_p2_config(tiny=True)
    batch = make_synthetic_p2_dataset(n_samples=16, seed=19, config=cfg)
    model = P2Model(config=cfg, tiny=True)
    model.fit_smoke(batch)

    sc, raw = _single_sample(batch, 3)
    assert model.trained_through is not None
    rt = add_xnys_sessions(model.trained_through, 12)
    pred_before = model.predict(run_time=rt, score_inputs=sc, raw_inputs=raw, fold_id="live")

    # Directory checkpoint
    ckpt_dir = tmp_path / "p2_ckpt_dir"
    model.save(ckpt_dir)
    loaded_dir = P2Model.load(ckpt_dir)
    pred_dir = loaded_dir.predict(run_time=rt, score_inputs=sc, raw_inputs=raw, fold_id="live")
    assert np.allclose(pred_before["value"].to_numpy(), pred_dir["value"].to_numpy(), atol=0.0, rtol=0.0)
    assert loaded_dir.trained_through == model.trained_through
    assert loaded_dir.n_parameters == model.n_parameters

    # Single .pt file + sidecar .meta.json checkpoint
    ckpt_file = tmp_path / "p2_model.pt"
    model.save(ckpt_file)
    loaded_file = P2Model.load(ckpt_file)
    pred_file = loaded_file.predict(run_time=rt, score_inputs=sc, raw_inputs=raw, fold_id="live")
    assert np.allclose(pred_before["value"].to_numpy(), pred_file["value"].to_numpy(), atol=0.0, rtol=0.0)


def test_fake_tables_pit_causality_and_smoke_and_lock(tmp_path: Path) -> None:
    tables = load_fake_tables()
    cfg = load_p2_config(tiny=True)
    intl_etfs = set(cfg["assets"]["intl_etfs"])
    rt_list = sorted(
        tables["labels"].loc[
            (tables["labels"]["label_name"] == cfg["label_name"])
            & (tables["labels"]["asset_id"].isin(intl_etfs)),
            "run_time",
        ].unique()
    )
    rt = rt_list[-1]

    # Baseline PIT extraction
    sc_base, raw_base = extract_p2_features_at_time(
        run_time=rt,
        series=tables["series"],
        p1_scores=tables["scores"],
        config=cfg,
        enforce_oof_gap=True,
    )

    # Inject future known_time > rt row AND a later macro revision for an old event_time
    poison_rows = pd.DataFrame(
        [
            {
                "asset_id": "MCHI",
                "event_time": rt,
                "known_time": rt + pd.Timedelta(minutes=1),
                "field": "close_1d",
                "value": 999999.0,
                "source": "poison_future",
            },
            {
                "asset_id": "MACRO",
                "event_time": rt - pd.Timedelta(days=20),
                "known_time": rt + pd.Timedelta(minutes=5),
                "field": "global_liquidity",
                "value": -999999.0,
                "source": "poison_rev_future",
            },
            {
                "asset_id": "CN",
                "event_time": tables["series"].loc[
                    (tables["series"]["asset_id"] == "CN") & (tables["series"]["field"] == "policy_rate"),
                    "event_time",
                ].min(),
                "known_time": rt - pd.Timedelta(hours=1),
                "field": "policy_rate",
                "value": 99.9,
                "source": "zzz_revision_after_first_pub",
            },
        ]
    )
    poisoned_series = pd.concat([tables["series"], poison_rows], ignore_index=True)
    sc_pois, raw_pois = extract_p2_features_at_time(
        run_time=rt,
        series=poisoned_series,
        p1_scores=tables["scores"],
        config=cfg,
        enforce_oof_gap=True,
    )
    assert np.allclose(sc_base["P1"]["value"], sc_pois["P1"]["value"], atol=0.0, rtol=0.0)
    assert np.allclose(
        raw_base["intl_etf_candles"]["daily"],
        raw_pois["intl_etf_candles"]["daily"],
        atol=0.0,
        rtol=0.0,
    )
    assert np.allclose(raw_base["global_liquidity"], raw_pois["global_liquidity"], atol=0.0, rtol=0.0)
    assert np.allclose(
        raw_base["interest_rate_movement"], raw_pois["interest_rate_movement"], atol=0.0, rtol=0.0
    )

    # Full fake-tables smoke train + score_p2 end-to-end on CPU
    ckpt_dir = tmp_path / "p2_smoke"
    res = train_smoke(n_samples=12, tiny=True, out_dir=ckpt_dir, use_fake_tables=True)
    assert res["device"] == "cpu"
    assert np.isfinite(res["metrics"]["final_loss"])

    out_pq = tmp_path / "p2_scores.parquet"
    scored = score_p2(
        model=ckpt_dir,
        run_times=rt_list[-2:],
        series=tables["series"],
        p1_scores=tables["scores"],
        fold_id="wf_fake_1",
        trained_through=subtract_xnys_sessions(rt_list[-2], 12),
        device="cpu",
        out_path=out_pq,
    )
    assert len(scored) == 18
    assert out_pq.is_file()
    validate_scores(scored, enforce_oof_gap=True, allow_live=False)

    # Check build_p2_batch_from_tables returns aligned targets
    batch_tbl = build_p2_batch_from_tables(
        run_times=rt_list[-4:],
        series=tables["series"],
        scores=tables["scores"],
        labels=tables["labels"],
        config=cfg,
        enforce_oof_gap=True,
    )
    assert batch_tbl["targets"].shape == (4, 9)
    assert np.isfinite(batch_tbl["targets"]).any()

    # Hard training lock enforcement: real-data entrypoints MUST fail when gate is unsigned
    with pytest.raises(DataGateLockedError):
        train_p2(
            series_path=tmp_path / "nonexistent_series.parquet",
            labels_path=tmp_path / "nonexistent_labels.parquet",
            device="cpu",
        )

    model = P2Model(config=cfg, tiny=True)
    synth = make_synthetic_p2_dataset(n_samples=4, config=cfg)
    with pytest.raises(DataGateLockedError):
        model.fit(synth, device="cpu")

    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda")
