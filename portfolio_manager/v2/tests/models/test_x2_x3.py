"""Unit and contract tests for Wave 1 Task M9: Models X2 (VSSM) and X3 (MAE)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts.calendar import subtract_xnys_sessions
from contracts.schemas import SCORES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import FULL_MACRO_SET_RAW, WIRING_TABLE
from src.lock import DataGateLockedError, enforce_cpu_when_locked
from src.models.x2 import (
    X2_FEATURE_NAMES,
    X2_RAW_KEYS,
    X2ConsumerWellbeingModel,
    build_x2_dataset_from_tables,
    extract_x2_inputs_from_tables,
    load_x2_config,
    score_x2,
    write_x2_scores,
)
from src.models.x2 import (
    train_real as train_x2_real,
)
from src.models.x2 import (
    train_smoke as train_x2_smoke,
)
from src.models.x3 import (
    X3_INTL_ETFS,
    X3_OUTPUT_NAMES,
    X3_RAW_KEYS,
    X3GlobalHealthModel,
    build_x3_dataset_from_tables,
    extract_x3_inputs_from_tables,
    load_x3_config,
    score_x3,
    write_x3_scores,
)
from src.models.x3 import (
    train_real as train_x3_real,
)
from src.models.x3 import (
    train_smoke as train_x3_smoke,
)
from tests.fake_data.loader import load_fake_tables


def _make_synthetic_x2_factor_dataset(
    n_samples: int = 32,
    seq_len: int = 12,
    n_features: int = len(X2_FEATURE_NAMES),
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Generate latent-trend macro sequences where consumer_sentiment_umich = +g_t + noise."""
    rng = np.random.default_rng(seed)
    umich_idx = X2_FEATURE_NAMES.index("consumer_sentiment_umich")
    loadings = rng.choice([-1.0, 1.0], size=n_features) * rng.uniform(0.7, 1.4, size=n_features)
    loadings[umich_idx] = 1.5  # strongly positive relationship with common factor g_t

    x = np.zeros((n_samples, seq_len, n_features), dtype=np.float32)
    for i in range(n_samples):
        g = np.zeros(seq_len, dtype=np.float64)
        g[0] = rng.normal(0.0, 1.2)
        for t in range(1, seq_len):
            g[t] = 0.85 * g[t - 1] + rng.normal(0.0, 0.5)
        x[i] = (g[:, None] * loadings[None, :] + rng.normal(0.0, 0.08, size=(seq_len, n_features))).astype(
            np.float32
        )
    m = np.zeros_like(x, dtype=np.float32)
    return {
        "x": x,
        "m": m,
        "ref_values": x[:, :, umich_idx].copy(),
        "ref_mask": m[:, :, umich_idx].copy(),
        "trained_through": pd.Timestamp("2025-01-10T21:00:00Z"),
    }


def _make_synthetic_x3_factor_dataset(
    n_samples: int = 32,
    n_features: int = 51,
    seed: int = 321,
) -> dict[str, np.ndarray]:
    """Generate synthetic macro+P2 vectors driven by a dominant global cycle g_t."""
    rng = np.random.default_rng(seed)
    g = rng.normal(0.0, 1.5, size=(n_samples, 1))
    loadings = (rng.choice([-1.0, 1.0], size=(1, n_features)) * rng.uniform(0.6, 1.5, size=(1, n_features)))
    g2 = rng.normal(0.0, 0.4, size=(n_samples, 1))
    l2 = rng.normal(0.0, 0.5, size=(1, n_features))
    x = (g * loadings + g2 * l2 + rng.normal(0.0, 0.05, size=(n_samples, n_features))).astype(np.float32)
    m = np.zeros_like(x, dtype=np.float32)
    ref_v = (1.5 * g[:, 0] + rng.normal(0.0, 0.05, size=n_samples)).astype(np.float32)
    ref_m = np.zeros(n_samples, dtype=np.float32)
    return {
        "x": x,
        "m": m,
        "ref_values": ref_v,
        "ref_mask": ref_m,
        "trained_through": pd.Timestamp("2025-01-10T21:00:00Z"),
    }


def _make_p2_df(
    run_time: pd.Timestamp,
    values: dict[str, tuple[float, int]],
    *,
    fold_id: str = "wf_test",
    gap_days: int = 12,
) -> pd.DataFrame:
    tt = subtract_xnys_sessions(run_time, gap_days)
    rows = []
    for aid, (val, mf) in values.items():
        rows.append(
            {
                "run_time": run_time,
                "model_id": "P2",
                "output_name": "intl_etf_score",
                "asset_id": aid,
                "value": float(val),
                "missing_flag": np.int8(mf),
                "fold_id": fold_id,
                "trained_through": tt,
            }
        )
    return pd.DataFrame(rows)[list(SCORES_COLUMNS)]


# ---------------------------------------------------------------------------
# 1. Exact Wiring Table & Output Schema
# ---------------------------------------------------------------------------


def test_x2_wiring_and_output_schema() -> None:
    assert X2_RAW_KEYS == WIRING_TABLE["X2"].raw_inputs
    assert WIRING_TABLE["X2"].upstream_scores == ()
    tables = load_fake_tables()
    series_df = tables["series"]
    cfg = load_x2_config(tiny=True)
    default_cfg = load_x2_config(tiny=False)

    default_model = X2ConsumerWellbeingModel(config=default_cfg)
    tiny_model = X2ConsumerWellbeingModel(config=cfg)
    assert default_model.count_parameters() > tiny_model.count_parameters() > 0

    ds = build_x2_dataset_from_tables(series_df, cfg, max_samples=32)
    tiny_model.fit_smoke(ds)

    rt = ds["run_times"][-1]
    s_in, r_in = extract_x2_inputs_from_tables(series_df, rt, cfg)
    assert set(s_in.keys()) == set()
    assert set(r_in.keys()) == set(WIRING_TABLE["X2"].raw_inputs)

    out = tiny_model.predict(run_time=rt, score_inputs=s_in, raw_inputs=r_in, fold_id="live")
    assert list(out.columns) == list(SCORES_COLUMNS)
    assert len(out) == 1
    assert out.iloc[0]["model_id"] == "X2"
    assert out.iloc[0]["output_name"] == "consumer_wellbeing"
    assert out.iloc[0]["asset_id"] == "MACRO"
    assert out.iloc[0]["missing_flag"] == 0
    assert np.isfinite(out.iloc[0]["value"])
    validate_scores(out, enforce_oof_gap=True, allow_live=True)

    # Extra score input forbidden
    with pytest.raises(ValueError, match="Wiring violation for X2"):
        tiny_model.predict(run_time=rt, score_inputs={"P1": pd.DataFrame()}, raw_inputs=r_in)

    # Extra raw input forbidden
    bad_raw = {**r_in, "move_index": pd.DataFrame()}
    with pytest.raises(ValueError, match="Wiring violation for X2"):
        tiny_model.predict(run_time=rt, score_inputs={}, raw_inputs=bad_raw)

    # Missing required raw input forbidden
    incomplete_raw = {k: v for k, v in r_in.items() if k != "sofr"}
    with pytest.raises(ValueError, match="Missing required wiring inputs for X2"):
        tiny_model.predict(run_time=rt, score_inputs={}, raw_inputs=incomplete_raw)


def test_x3_wiring_and_output_schema() -> None:
    assert X3_RAW_KEYS == FULL_MACRO_SET_RAW == WIRING_TABLE["X3"].raw_inputs
    assert WIRING_TABLE["X3"].upstream_scores == ("P2",)
    assert X3_OUTPUT_NAMES == WIRING_TABLE["X3"].output_names

    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]
    cfg = load_x3_config(tiny=True)
    default_cfg = load_x3_config(tiny=False)

    default_model = X3GlobalHealthModel(config=default_cfg)
    tiny_model = X3GlobalHealthModel(config=cfg)
    assert default_model.count_parameters() > tiny_model.count_parameters() > 0

    ds = build_x3_dataset_from_tables(series_df, scores_df, cfg, max_samples=32)
    tiny_model.fit_smoke(ds)

    rt = ds["run_times"][-1]
    s_in, r_in = extract_x3_inputs_from_tables(series_df, scores_df, rt, cfg)
    assert set(s_in.keys()) == {"P2"}
    assert set(r_in.keys()) == set(FULL_MACRO_SET_RAW)
    assert "world_industrial_production" not in r_in

    out = tiny_model.predict(run_time=rt, score_inputs=s_in, raw_inputs=r_in, fold_id="live")
    assert list(out.columns) == list(SCORES_COLUMNS)
    assert len(out) == 4
    assert list(out["output_name"]) == list(X3_OUTPUT_NAMES)
    assert (out["model_id"] == "X3").all()
    assert (out["asset_id"] == "MACRO").all()
    assert (out["missing_flag"] == 0).all()
    assert np.isfinite(out["value"].to_numpy(dtype=np.float64)).all()
    validate_scores(out, enforce_oof_gap=True, allow_live=True)

    # Extra score input forbidden
    with pytest.raises(ValueError, match="Wiring violation for X3"):
        tiny_model.predict(run_time=rt, score_inputs={**s_in, "P1": pd.DataFrame()}, raw_inputs=r_in)

    # Missing P2 score input forbidden
    with pytest.raises(ValueError, match="Missing required wiring inputs for X3"):
        tiny_model.predict(run_time=rt, score_inputs={}, raw_inputs=r_in)

    # Extra raw input (even reference series) forbidden
    with pytest.raises(ValueError, match="Wiring violation for X3"):
        tiny_model.predict(
            run_time=rt,
            score_inputs=s_in,
            raw_inputs={**r_in, "world_industrial_production": pd.DataFrame()},
        )


# ---------------------------------------------------------------------------
# 2. Memorize / Reconstruct 32 Fake Examples + Sign-Pinning Across Seeds
# ---------------------------------------------------------------------------


def test_x2_memorizes_32_and_sign_pinning_stability_across_seeds() -> None:
    ds = _make_synthetic_x2_factor_dataset(n_samples=32, seq_len=12, seed=7)
    umich_last = ds["ref_values"][:, -1]

    preds_by_seed: list[np.ndarray] = []
    for seed in (0, 1, 2, 3, 4):
        cfg = load_x2_config(tiny=True)
        cfg["smoke_training"]["seed"] = seed
        cfg["smoke_training"]["max_epochs"] = 200
        model = X2ConsumerWellbeingModel(config=cfg)
        metrics = model.fit_smoke(ds)

        assert metrics["final_loss"] < metrics["init_loss"]
        assert metrics["mse_reduction_frac"] > 0.70
        assert 0.0 < metrics["learned_ar_coef"] < 0.99
        assert metrics["sign_multiplier"] in (-1.0, 1.0)
        assert metrics["train_ref_corr"] >= 0.0

        z_last = model.filter_latent(ds["x"], ds["m"])[:, -1]
        corr_ref = float(np.corrcoef(z_last, umich_last)[0, 1])
        assert corr_ref > 0.70
        preds_by_seed.append(z_last)

    for i in range(len(preds_by_seed)):
        for j in range(i + 1, len(preds_by_seed)):
            pair_corr = float(np.corrcoef(preds_by_seed[i], preds_by_seed[j])[0, 1])
            assert pair_corr > 0.70, f"X2 sign flip across seeds {i} vs {j}: corr={pair_corr:.3f}"

    # Explicitly invert training reference series -> sign_multiplier flips, corr stays >= 0
    ds_pos = dict(ds)
    ds_neg = {**ds, "ref_values": -ds["ref_values"]}
    cfg_same = load_x2_config(tiny=True)
    cfg_same["smoke_training"]["seed"] = 11
    m_pos = X2ConsumerWellbeingModel(config=cfg_same)
    m_neg = X2ConsumerWellbeingModel(config=cfg_same)
    met_pos = m_pos.fit_smoke(ds_pos)
    met_neg = m_neg.fit_smoke(ds_neg)
    assert m_pos.sign_multiplier == -m_neg.sign_multiplier
    assert met_pos["train_ref_corr"] >= 0.0
    assert met_neg["train_ref_corr"] >= 0.0


def test_x3_memorizes_32_and_sign_pinning_stability_across_seeds() -> None:
    cfg_base = load_x3_config(tiny=True)
    n_feat = len(X3GlobalHealthModel(config=cfg_base).feature_names)
    ds = _make_synthetic_x3_factor_dataset(n_samples=32, n_features=n_feat, seed=19)
    wip_ref = ds["ref_values"]

    pc1_by_seed: list[np.ndarray] = []
    for seed in (0, 1, 2, 3, 4):
        cfg = load_x3_config(tiny=True)
        cfg["smoke_training"]["seed"] = seed
        cfg["smoke_training"]["max_epochs"] = 220
        model = X3GlobalHealthModel(config=cfg)
        metrics = model.fit_smoke(ds)

        assert metrics["final_full_mse"] < metrics["init_full_mse"]
        assert metrics["mse_reduction_frac"] > 0.70
        assert metrics["train_ref_corr"] >= 0.0
        assert model.shrink is not None
        comp = np.asarray(model.shrink.components, dtype=np.float64)
        assert comp.shape == (4, cfg["architecture"]["enc_dim"])
        # PCA directions must be orthonormal
        assert np.allclose(comp @ comp.T, np.eye(4), atol=1e-6)
        evr = np.asarray(model.shrink.explained_var_ratio)
        assert np.all(np.diff(evr) <= 1e-12)

        scores = model.transform_health_scores(ds["x"], ds["m"])
        assert scores.shape == (32, 4)
        assert np.isfinite(scores).all()
        corr_ref = float(np.corrcoef(scores[:, 0], wip_ref)[0, 1])
        assert corr_ref > 0.70
        pc1_by_seed.append(scores[:, 0])

    for i in range(len(pc1_by_seed)):
        for j in range(i + 1, len(pc1_by_seed)):
            pair_corr = float(np.corrcoef(pc1_by_seed[i], pc1_by_seed[j])[0, 1])
            assert pair_corr > 0.70, f"X3 sign flip across seeds {i} vs {j}: corr={pair_corr:.3f}"

    # Explicitly invert world_industrial_production -> sign_vector[0] flips, corr stays >= 0
    ds_neg = {**ds, "ref_values": -ds["ref_values"]}
    cfg_same = load_x3_config(tiny=True)
    cfg_same["smoke_training"]["seed"] = 17
    m_pos = X3GlobalHealthModel(config=cfg_same)
    m_neg = X3GlobalHealthModel(config=cfg_same)
    m_pos.fit_smoke(ds)
    m_neg.fit_smoke(ds_neg)
    assert m_pos.shrink is not None and m_neg.shrink is not None
    assert m_pos.shrink.sign_vector[0] == -m_neg.shrink.sign_vector[0]
    assert m_pos.train_ref_corr is not None and m_pos.train_ref_corr >= 0.0
    assert m_neg.train_ref_corr is not None and m_neg.train_ref_corr >= 0.0


# ---------------------------------------------------------------------------
# 3. Missing Values, Skipped Branches (P2 missing_flag=1), & Strict Causality
# ---------------------------------------------------------------------------


def test_x2_causality_pit_revisions_and_missing_values() -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    cfg = load_x2_config(tiny=True)
    ds = build_x2_dataset_from_tables(series_df, cfg, max_samples=32)
    model = X2ConsumerWellbeingModel(config=cfg)
    model.fit_smoke(ds)

    # Strict encoder causality: perturbing t >= 6 must not alter mu[:, :6]
    x_a = ds["x"][:4].copy()
    x_b = x_a.copy()
    x_b[:, 6:, :] = x_b[:, 6:, :] + 50.0
    mu_a = model.filter_latent(x_a, ds["m"][:4])
    mu_b = model.filter_latent(x_b, ds["m"][:4])
    assert np.allclose(mu_a[:, :6], mu_b[:, :6], atol=0.0, rtol=0.0)

    # Future known_time poison and macro revision poison produce exact identical outputs
    rt = ds["run_times"][-1]
    s_in, r_in = extract_x2_inputs_from_tables(series_df, rt, cfg)
    base_out = model.predict(run_time=rt, score_inputs=s_in, raw_inputs=r_in, fold_id="live")

    future_row = pd.DataFrame(
        [
            {
                "asset_id": "MACRO",
                "event_time": rt - pd.Timedelta(days=1),
                "known_time": rt + pd.Timedelta(hours=1),
                "field": "dxy",
                "value": 99999.0,
                "source": "poison_future",
            }
        ]
    )
    existing_dxy = r_in["dollar_value"].iloc[[0]].copy()
    existing_dxy["known_time"] = existing_dxy["known_time"] + pd.Timedelta(minutes=30)
    existing_dxy["value"] = -12345.0
    existing_dxy["source"] = "poison_revision"
    poison_raw = dict(r_in)
    poison_raw["dollar_value"] = pd.concat([r_in["dollar_value"], future_row, existing_dxy], ignore_index=True)
    poison_out = model.predict(run_time=rt, score_inputs={}, raw_inputs=poison_raw, fold_id="live")
    assert np.allclose(base_out["value"].to_numpy(), poison_out["value"].to_numpy(), atol=0.0, rtol=0.0)

    # Scattered NaN / Inf and missing consumer_sentiment_umich
    nan_raw = {k: v.copy() for k, v in r_in.items()}
    nan_raw["sentiment_positioning"] = nan_raw["sentiment_positioning"].loc[
        nan_raw["sentiment_positioning"]["field"] != "consumer_sentiment_umich"
    ].copy()
    nan_raw["sofr"].iloc[0, nan_raw["sofr"].columns.get_loc("value")] = np.nan
    nan_raw["inflation"].iloc[0, nan_raw["inflation"].columns.get_loc("value")] = np.inf
    nan_out = model.predict(run_time=rt, score_inputs={}, raw_inputs=nan_raw, fold_id="live")
    assert np.isfinite(nan_out.iloc[0]["value"])
    assert nan_out.iloc[0]["missing_flag"] == 0

    # All inputs None/missing -> finite output + missing_flag=1
    empty_raw = {k: None for k in X2_RAW_KEYS}
    empty_out = model.predict(run_time=rt, score_inputs={}, raw_inputs=empty_raw, fold_id="live")
    assert np.isfinite(empty_out.iloc[0]["value"])
    assert empty_out.iloc[0]["missing_flag"] == 1


def test_x3_missing_p2_and_values_and_pit_and_oof_gap() -> None:
    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]
    cfg = load_x3_config(tiny=True)
    ds = build_x3_dataset_from_tables(series_df, scores_df, cfg, max_samples=32)
    model = X3GlobalHealthModel(config=cfg)
    model.fit_smoke(ds)

    rt = ds["run_times"][-1]
    s_in, r_in = extract_x3_inputs_from_tables(series_df, scores_df, rt, cfg)

    # P2=None must give EXACT same output as P2 rows with missing_flag=1 & garbage value=1e9
    out_none = model.predict(run_time=rt, score_inputs={"P2": None}, raw_inputs=r_in, fold_id="live")
    p2_garbage = _make_p2_df(rt, {etf: (1e9, 1) for etf in X3_INTL_ETFS})
    out_skip = model.predict(run_time=rt, score_inputs={"P2": p2_garbage}, raw_inputs=r_in, fold_id="live")
    assert np.allclose(out_none["value"].to_numpy(), out_skip["value"].to_numpy(), atol=0.0, rtol=0.0)
    assert np.isfinite(out_skip["value"].to_numpy()).all()

    # Newer P2 row with missing_flag=1 overrides older missing_flag=0 row
    p2_old = _make_p2_df(rt - pd.Timedelta(days=4), {etf: (2.5, 0) for etf in X3_INTL_ETFS})
    p2_new_skip = _make_p2_df(rt, {etf: (-9e8, 1) for etf in X3_INTL_ETFS})
    out_override = model.predict(
        run_time=rt,
        score_inputs={"P2": pd.concat([p2_old, p2_new_skip], ignore_index=True)},
        raw_inputs=r_in,
        fold_id="live",
    )
    assert np.allclose(out_none["value"].to_numpy(), out_override["value"].to_numpy(), atol=0.0, rtol=0.0)

    # Scattered NaN / Inf in macro features
    noisy_raw = {k: v.copy() for k, v in r_in.items()}
    noisy_raw["dollar_value"].iloc[0, noisy_raw["dollar_value"].columns.get_loc("value")] = np.nan
    noisy_raw["move_index"].iloc[0, noisy_raw["move_index"].columns.get_loc("value")] = -np.inf
    out_noisy = model.predict(run_time=rt, score_inputs=s_in, raw_inputs=noisy_raw, fold_id="live")
    assert np.isfinite(out_noisy["value"].to_numpy()).all()
    assert (out_noisy["missing_flag"] == 0).all()

    # Future known_time poison & macro revision poison
    base_out = model.predict(run_time=rt, score_inputs=s_in, raw_inputs=r_in, fold_id="live")
    future_row = pd.DataFrame(
        [
            {
                "asset_id": "MACRO",
                "event_time": rt - pd.Timedelta(days=1),
                "known_time": rt + pd.Timedelta(hours=2),
                "field": "sofr",
                "value": 9999.0,
                "source": "poison_future",
            }
        ]
    )
    rev_row = r_in["sofr"].iloc[[0]].copy()
    rev_row["known_time"] = rev_row["known_time"] + pd.Timedelta(minutes=15)
    rev_row["value"] = -7777.0
    rev_row["source"] = "poison_revision"
    poison_raw = dict(r_in)
    poison_raw["sofr"] = pd.concat([r_in["sofr"], future_row, rev_row], ignore_index=True)
    p2_future = _make_p2_df(rt + pd.Timedelta(days=1), {etf: (99.0, 0) for etf in X3_INTL_ETFS})
    poison_scores = {"P2": pd.concat([s_in["P2"], p2_future], ignore_index=True)}
    out_poison = model.predict(run_time=rt, score_inputs=poison_scores, raw_inputs=poison_raw, fold_id="live")
    assert np.allclose(base_out["value"].to_numpy(), out_poison["value"].to_numpy(), atol=0.0, rtol=0.0)

    # All macro + P2 missing -> finite outputs + missing_flag=1
    all_none = {k: None for k in FULL_MACRO_SET_RAW}
    out_empty = model.predict(run_time=rt, score_inputs={"P2": None}, raw_inputs=all_none, fold_id="live")
    assert np.isfinite(out_empty["value"].to_numpy()).all()
    assert (out_empty["missing_flag"] == 1).all()

    # OOF purge gap violation on P2 rejected during dataset build
    bad_p2 = _make_p2_df(rt, {"MCHI": (0.2, 0)}, gap_days=2)
    with pytest.raises(ContractViolationError, match="OOF XNYS purge gap violation"):
        build_x3_dataset_from_tables(series_df, bad_p2, cfg, max_samples=8, enforce_p2_oof_gap=True)


# ---------------------------------------------------------------------------
# 4. Save / Reload Identical Outputs
# ---------------------------------------------------------------------------


def test_x2_and_x3_save_reload_exact_match(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series_df, scores_df = tables["series"], tables["scores"]

    # X2
    cfg2 = load_x2_config(tiny=True)
    ds2 = build_x2_dataset_from_tables(series_df, cfg2, max_samples=32)
    m2 = X2ConsumerWellbeingModel(config=cfg2)
    m2.fit_smoke(ds2)
    rt2 = ds2["run_times"][-1]
    s2, r2 = extract_x2_inputs_from_tables(series_df, rt2, cfg2)
    p2_before = m2.predict(run_time=rt2, score_inputs=s2, raw_inputs=r2, fold_id="live")
    ckpt2 = m2.save(tmp_path / "x2_ckpt")
    m2_loaded = X2ConsumerWellbeingModel.load(ckpt2, device="cpu")
    p2_after = m2_loaded.predict(run_time=rt2, score_inputs=s2, raw_inputs=r2, fold_id="live")
    assert m2_loaded.sign_multiplier == m2.sign_multiplier
    assert np.allclose(p2_before["value"].to_numpy(), p2_after["value"].to_numpy(), atol=0.0, rtol=0.0)

    # X3
    cfg3 = load_x3_config(tiny=True)
    ds3 = build_x3_dataset_from_tables(series_df, scores_df, cfg3, max_samples=32)
    m3 = X3GlobalHealthModel(config=cfg3)
    m3.fit_smoke(ds3)
    rt3 = ds3["run_times"][-1]
    s3, r3 = extract_x3_inputs_from_tables(series_df, scores_df, rt3, cfg3)
    p3_before = m3.predict(run_time=rt3, score_inputs=s3, raw_inputs=r3, fold_id="live")
    ckpt3 = m3.save(tmp_path / "x3_ckpt")
    m3_loaded = X3GlobalHealthModel.load(ckpt3, device="cpu")
    p3_after = m3_loaded.predict(run_time=rt3, score_inputs=s3, raw_inputs=r3, fold_id="live")
    assert m3_loaded.shrink is not None and m3.shrink is not None
    assert m3_loaded.shrink.sign_vector == m3.shrink.sign_vector
    assert np.allclose(p3_before["value"].to_numpy(), p3_after["value"].to_numpy(), atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 5. CPU Smoke Scripts, Scoring Parquet Writers & Data Gate Lock Enforcement
# ---------------------------------------------------------------------------


def test_smoke_runners_scoring_and_data_gate_lock(tmp_path: Path) -> None:
    missing_gate = tmp_path / "nonexistent_gate.json"

    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda", gate_path=missing_gate)
    with pytest.raises(DataGateLockedError):
        train_x2_real(gate_path=missing_gate, out_dir=tmp_path / "x2_blocked")
    with pytest.raises(DataGateLockedError):
        train_x3_real(gate_path=missing_gate, out_dir=tmp_path / "x3_blocked")

    cfg2 = load_x2_config(tiny=True)
    cfg3 = load_x3_config(tiny=True)
    tables = load_fake_tables()
    ds2 = build_x2_dataset_from_tables(tables["series"], cfg2, max_samples=16)
    ds3 = build_x3_dataset_from_tables(tables["series"], tables["scores"], cfg3, max_samples=16)
    with pytest.raises(DataGateLockedError):
        X2ConsumerWellbeingModel(config=cfg2).fit(ds2, gate_path=missing_gate)
    with pytest.raises(DataGateLockedError):
        X3GlobalHealthModel(config=cfg3).fit(ds3, gate_path=missing_gate)

    # CPU-only smoke train + score + parquet write
    m2, met2 = train_x2_smoke(out_dir=tmp_path / "x2_smoke", n_samples=32, use_tiny=True)
    assert met2["final_loss"] < met2["init_loss"]
    rt_score = tables["series"]["event_time"].max()
    sc2 = score_x2(m2, tables["series"], [rt_score], fold_id="live")
    p2_path = write_x2_scores(sc2, tmp_path / "x2_scores.parquet", allow_live=True)
    assert len(read_parquet(p2_path, "scores")) == 1

    m3, met3 = train_x3_smoke(out_dir=tmp_path / "x3_smoke", n_samples=32, use_tiny=True)
    assert met3["final_full_mse"] < met3["init_full_mse"]
    sc3 = score_x3(m3, tables["series"], tables["scores"], [rt_score], fold_id="live")
    p3_path = write_x3_scores(sc3, tmp_path / "x3_scores.parquet", allow_live=True)
    assert len(read_parquet(p3_path, "scores")) == 4
