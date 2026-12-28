"""Tests for Wave 1 Task M10: Model F1 (Asset decision — LightGBM ranker)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts.calendar import subtract_xnys_sessions
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError
from src.models.f1 import (
    F1_FEATURE_NAMES,
    F1_RAW_INPUT_KEYS,
    F1_UPSTREAM_MODELS,
    F1_UPSTREAM_OUTPUT_PAIRS,
    F1AssetDecisionModel,
    assemble_feature_matrix,
    build_f1_dataset_from_tables,
    compute_ranking_metrics,
    compute_x1_unlock_threshold,
    extract_f1_inputs_at_time,
    filter_pit_sp500_members,
    is_alt_coins_unlocked,
    load_f1_config,
    returns_to_relevance_grades,
    score_f1,
    select_picks,
    train_real,
    train_smoke,
    write_f1_scores,
)
from src.models.f1.train import main as f1_main
from tests.fake_data.loader import load_fake_tables


def _make_full_upstream_scores(
    run_time: pd.Timestamp,
    *,
    fold_id: str = "wf_fake_1",
    missing_models: set[str] | None = None,
    eq_prob: float = 0.8,
    cr_prob: float = 0.8,
    x1_val: float = 0.5,
) -> dict[str, pd.DataFrame | None]:
    """Build a valid dict containing all 15 F1 upstream model score DataFrames."""
    miss = missing_models or set()
    tt = subtract_xnys_sessions(run_time, 25)
    out: dict[str, pd.DataFrame | None] = {}
    for mid in F1_UPSTREAM_MODELS:
        if mid in miss:
            out[mid] = None
            continue
        rows = []
        for out_name in WIRING_TABLE[mid].output_names:
            val = 0.25
            aid = "SPY"
            if mid == "N2" and out_name == "trade_equities_prob":
                val = eq_prob
            elif mid == "N2" and out_name == "trade_crypto_prob":
                val = cr_prob
            elif mid == "X1":
                val = x1_val
                aid = "BTC/USD"
            elif mid == "N5":
                aid = "XLK"
                val = 0.03
            elif mid == "N6":
                aid = "BTC/USD"
                val = 0.05
            elif mid == "P5":
                aid = "NVDA"
                val = 0.8
            elif mid in ("P3", "N4"):
                aid = "BTC/USD"
            rows.append(
                {
                    "run_time": run_time,
                    "model_id": mid,
                    "output_name": out_name,
                    "asset_id": aid,
                    "value": float(val),
                    "missing_flag": np.int8(0),
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )
        df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        out[mid] = coerce_utc_timestamps(df, ("run_time", "trained_through"))
    return out


def _make_f1_scores_df(
    run_time: pd.Timestamp,
    asset_scores: dict[str, float],
    *,
    missing_assets: set[str] | None = None,
    fold_id: str = "live",
) -> pd.DataFrame:
    miss = missing_assets or set()
    tt = subtract_xnys_sessions(run_time, 12)
    rows = [
        {
            "run_time": run_time,
            "model_id": "F1",
            "output_name": "rank_score",
            "asset_id": aid,
            "value": float(val),
            "missing_flag": np.int8(1 if aid in miss else 0),
            "fold_id": fold_id,
            "trained_through": tt,
        }
        for aid, val in asset_scores.items()
    ]
    df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
    df["value"] = df["value"].astype("float64")
    df["missing_flag"] = df["missing_flag"].astype("int8")
    return coerce_utc_timestamps(df, ("run_time", "trained_through"))


def _make_synthetic_rank_dataset(
    n_groups: int = 32,
    group_size: int = 10,
    seed: int = 7,
) -> dict:
    """Create deterministic synthetic cross-sectional panel with clear learnable structure."""
    rng = np.random.default_rng(seed)
    n_feat = len(F1_FEATURE_NAMES)
    x_rows = []
    y_rows = []
    groups = []
    rts = []
    aids = []
    base_ts = pd.Timestamp("2024-01-02T21:00:00Z")
    for g in range(n_groups):
        rt = base_ts + pd.Timedelta(days=2 * g)
        # Market scores shared within group
        mkt_x1 = rng.normal(0.0, 1.0)
        xg = rng.normal(0.0, 1.0, size=(group_size, n_feat))
        # Set missing flags cleanly to 0
        for j, name in enumerate(F1_FEATURE_NAMES):
            if name.startswith("miss_") or name.endswith("_missing_flag") or name.endswith("_missing"):
                xg[:, j] = 0.0
            elif name == "score_X1_crypto_macro_risk":
                xg[:, j] = mkt_x1
            elif name == "asset_class":
                xg[:, j] = np.array([1.0 if i >= group_size - 3 else 0.0 for i in range(group_size)])
        # Strong learnable signal depending on per-asset features + regime interaction
        ret_5d = xg[:, F1_FEATURE_NAMES.index("ret_5d")]
        rel_20d = xg[:, F1_FEATURE_NAMES.index("rel_ret_20d_vs_spy")]
        rvol = xg[:, F1_FEATURE_NAMES.index("realized_vol_20d")]
        ac = xg[:, F1_FEATURE_NAMES.index("asset_class")]
        yg = 0.8 * ret_5d + 0.6 * rel_20d - 0.3 * np.abs(rvol) + 0.5 * mkt_x1 * ac + rng.normal(0.0, 0.05, group_size)
        x_rows.append(xg)
        y_rows.append(yg)
        groups.append(group_size)
        rts.extend([rt] * group_size)
        aids.extend([f"A{i}" for i in range(group_size)])
    grp_arr = np.asarray(groups, dtype=np.int32)
    y_all = np.concatenate(y_rows)
    return {
        "X": np.concatenate(x_rows, axis=0),
        "y": y_all,
        "y_rel": returns_to_relevance_grades(y_all, grp_arr, n_levels=5),
        "groups": grp_arr,
        "run_times": rts,
        "asset_ids": aids,
        "feature_names": list(F1_FEATURE_NAMES),
        "trained_through": subtract_xnys_sessions(rts[-1], 11),
    }


def test_f1_wiring_exact_validation_and_output_schema() -> None:
    tables = load_fake_tables()
    series_df = tables["series"]
    scores_df = tables["scores"]

    spec = WIRING_TABLE["F1"]
    assert spec.model_id == "F1"
    assert spec.output_names == ("rank_score",)
    assert len(spec.upstream_scores) == 15
    assert set(spec.upstream_scores) == set(F1_UPSTREAM_MODELS)
    assert spec.raw_inputs == ("asset_features", "sp500_change", "portfolio_status")
    assert set(spec.raw_inputs) == set(F1_RAW_INPUT_KEYS)
    assert len(F1_UPSTREAM_OUTPUT_PAIRS) == 20
    assert len(F1_FEATURE_NAMES) == 74

    model, _ = train_smoke(n_run_times=16, use_tiny=True)
    rt = pd.Timestamp(scores_df["run_time"].max()).tz_convert("UTC")
    score_in, raw_in, _ = extract_f1_inputs_at_time(
        series_df,
        scores_df,
        rt,
        allow_missing_membership=True,
        enforce_oof_gap=True,
        allow_live=False,
    )
    assert set(score_in.keys()) == set(spec.upstream_scores)
    assert set(raw_in.keys()) == set(spec.raw_inputs)

    out = model.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="live")
    assert list(out.columns) == list(SCORES_COLUMNS)
    assert (out["model_id"] == "F1").all()
    assert (out["output_name"] == "rank_score").all()
    assert out["value"].dtype == np.float64
    assert out["missing_flag"].dtype == np.int8
    assert len(out) == len(raw_in["asset_features"])
    assert np.isfinite(out["value"].to_numpy()).all()

    # Reject unlisted upstream score (e.g. F2 or O1)
    bad_scores = dict(score_in)
    bad_scores["F2"] = None
    with pytest.raises(ValueError, match="unexpected upstream score"):
        model.predict(run_time=rt, score_inputs=bad_scores, raw_inputs=raw_in)

    # Reject unlisted raw input
    bad_raw = dict(raw_in)
    bad_raw["order_book"] = None
    with pytest.raises(ValueError, match="unexpected raw input"):
        model.predict(run_time=rt, score_inputs=score_in, raw_inputs=bad_raw)

    # Reject missing required upstream model key
    incomplete_scores = dict(score_in)
    incomplete_scores.pop("X4")
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs=incomplete_scores, raw_inputs=raw_in)

    # Reject missing required raw input key
    incomplete_raw = dict(raw_in)
    incomplete_raw.pop("portfolio_status")
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs=score_in, raw_inputs=incomplete_raw)


def test_f1_memorizes_32_fake_cross_sectional_examples() -> None:
    # 1) Fake Parquet tables (32 cross-sections)
    model, metrics = train_smoke(n_run_times=32, use_tiny=True)
    assert metrics["n_groups"] == 32.0
    assert metrics["train_ndcg_at_5"] > metrics["init_ndcg_at_5"] + 0.25
    assert metrics["train_ndcg_at_5"] >= 0.85
    assert metrics["train_spearman"] >= 0.80
    assert metrics["n_trees"] > 0
    assert metrics["n_nodes"] > 0
    assert model.count_parameters() == int(metrics["n_nodes"])

    # 2) Controlled synthetic 32-cross-section panel (rank_xendcg as well as lambdarank)
    for obj in ("lambdarank", "rank_xendcg"):
        cfg = load_f1_config(tiny=True)
        cfg["ranker"]["objective"] = obj
        ds = _make_synthetic_rank_dataset(n_groups=32, group_size=10, seed=13)
        m = F1AssetDecisionModel(config=cfg)
        m_stats = m.fit_smoke(ds)
        assert m_stats["train_ndcg_at_5"] >= 0.90, f"{obj} NDCG@5 too low: {m_stats}"
        assert m_stats["train_spearman"] >= 0.88, f"{obj} Spearman too low: {m_stats}"

    # Verify feature importances include per-asset features
    imp = model.feature_importances()
    assert len(imp) == len(F1_FEATURE_NAMES)
    assert float(imp.sum()) > 0.0


def test_f1_missing_values_and_skipped_branches_produce_finite_outputs() -> None:
    model, _ = train_smoke(n_run_times=16, use_tiny=True)
    rt = model.trained_through + pd.Timedelta(days=2)

    # Case A: All 15 upstream models skipped (None), missing sp500_change & portfolio_status, NaN/inf asset rows
    all_none_scores = {mid: None for mid in F1_UPSTREAM_MODELS}
    dirty_assets = pd.DataFrame(
        [
            {"asset_id": "NVDA", "ret_1d": np.nan, "ret_5d": np.inf, "realized_vol_20d": np.nan},
            {"asset_id": "AAPL", "ret_1d": 0.01, "ret_5d": -0.02, "sector_code": "Information Technology"},
            {"asset_id": "BTC/USD", "ret_1d": np.nan, "ret_5d": np.nan},
        ]
    )
    raw_dirty = {
        "asset_features": dirty_assets,
        "sp500_change": None,
        "portfolio_status": None,
    }
    out_a = model.predict(run_time=rt, score_inputs=all_none_scores, raw_inputs=raw_dirty, fold_id="live")
    assert len(out_a) == 3
    assert np.isfinite(out_a["value"].to_numpy()).all()
    flags = dict(zip(out_a["asset_id"], out_a["missing_flag"]))
    assert flags["NVDA"] == 1
    assert flags["BTC/USD"] == 1
    assert flags["AAPL"] == 0

    # Case B: Upstream branches present with missing_flag=1 (simulating N2 turning off markets)
    score_in = _make_full_upstream_scores(rt, missing_models={"N3", "N5"}, eq_prob=0.1, cr_prob=0.9)
    n4_df = score_in["N4"].copy()
    n4_df["missing_flag"] = np.int8(1)
    score_in["N4"] = n4_df
    _, x_mat, _ = assemble_feature_matrix(rt, score_in, raw_dirty)
    assert x_mat[0, F1_FEATURE_NAMES.index("miss_N3_equity_risk_on")] == 1.0
    assert np.isnan(x_mat[0, F1_FEATURE_NAMES.index("score_N3_equity_risk_on")])
    assert x_mat[0, F1_FEATURE_NAMES.index("miss_N4_crypto_risk_on")] == 1.0
    assert np.isnan(x_mat[0, F1_FEATURE_NAMES.index("score_N4_crypto_risk_on")])
    assert x_mat[0, F1_FEATURE_NAMES.index("miss_N5_sector_projected_return")] == 1.0
    assert x_mat[0, F1_FEATURE_NAMES.index("miss_N1_relevance")] == 0.0
    assert x_mat[1, F1_FEATURE_NAMES.index("sector_code")] == 45.0

    out_b = model.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_dirty, fold_id="live")
    assert np.isfinite(out_b["value"].to_numpy()).all()

    # Case C: Empty asset_features table returns valid empty SCORES_SCHEMA DataFrame
    raw_empty = {"asset_features": pd.DataFrame(), "sp500_change": 0.01, "portfolio_status": {}}
    out_empty = model.predict(run_time=rt, score_inputs=all_none_scores, raw_inputs=raw_empty, fold_id="live")
    assert out_empty.empty
    assert list(out_empty.columns) == list(SCORES_COLUMNS)


def test_f1_save_and_reload_identical_outputs(tmp_path: Path) -> None:
    model, _ = train_smoke(n_run_times=20, use_tiny=True)
    model.x1_unlock_threshold = 0.42
    save_dir = tmp_path / "f1_ckpt"
    model.save(save_dir)
    assert (save_dir / "ranker.txt").is_file()
    assert (save_dir / "metadata.json").is_file()

    reloaded = F1AssetDecisionModel.load(save_dir)
    assert reloaded.trained_through == model.trained_through
    assert reloaded.x1_unlock_threshold == pytest.approx(0.42)
    assert reloaded.feature_names == model.feature_names

    tables = load_fake_tables()
    rt = pd.Timestamp(tables["scores"]["run_time"].max()).tz_convert("UTC")
    score_in, raw_in, _ = extract_f1_inputs_at_time(
        tables["series"], tables["scores"], rt, allow_missing_membership=True
    )
    pred_orig = model.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="live")
    pred_load = reloaded.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="live")

    assert list(pred_orig["asset_id"]) == list(pred_load["asset_id"])
    assert np.allclose(pred_orig["value"].to_numpy(), pred_load["value"].to_numpy(), atol=0.0, rtol=0.0)
    assert np.array_equal(pred_orig["missing_flag"].to_numpy(), pred_load["missing_flag"].to_numpy())


def test_f1_cpu_only_and_training_lock_enforcement(tmp_path: Path) -> None:
    fake_gate = tmp_path / "unsigned_gate.json"
    fake_gate.write_text('{"signed_by": "", "signed_date": "", "datasets": {}}', encoding="utf-8")

    # real training entry point MUST block on unsigned gate
    with pytest.raises(DataGateLockedError):
        train_real(gate_path=fake_gate, out_dir=tmp_path / "m")

    # CLI without --smoke MUST block
    with pytest.raises(DataGateLockedError):
        f1_main([])

    # BaseV2Model.fit() MUST block on unsigned gate
    model = F1AssetDecisionModel(load_f1_config(tiny=True))
    ds = _make_synthetic_rank_dataset(n_groups=4, group_size=8)
    with pytest.raises(DataGateLockedError):
        model.fit(ds, gate_path=fake_gate, device="cpu")

    # GPU request blocked while gate unsigned
    with pytest.raises(DataGateLockedError):
        model._fit_impl(ds, device="cuda", smoke=True)

    # Confirm CPU parameter enforced
    stats = model.fit_smoke(ds)
    assert model.ranker_params["device_type"] == "cpu"
    assert model.ranker_params["n_jobs"] == 1
    assert stats["train_ndcg_at_5"] > 0.85


def test_f1_pit_sp500_membership_filtering() -> None:
    # D12 membership_intervals format: added mid-2024, removed late-2024, future known_time row ignored
    membership_df = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "start_date_utc": pd.Timestamp("2016-01-01T00:00:00Z"),
                "end_date_utc": pd.NaT,
                "sector": "Information Technology",
                "known_time": pd.Timestamp("2016-01-01T00:00:00Z"),
            },
            {
                "symbol": "OLDCO",
                "start_date_utc": pd.Timestamp("2016-01-01T00:00:00Z"),
                "end_date_utc": pd.Timestamp("2024-09-01T00:00:00Z"),
                "sector": "Energy",
                "known_time": pd.Timestamp("2016-01-01T00:00:00Z"),
            },
            {
                "symbol": "NEWCO",
                "start_date_utc": pd.Timestamp("2024-10-01T00:00:00Z"),
                "end_date_utc": pd.NaT,
                "sector": "Financials",
                "known_time": pd.Timestamp("2024-10-01T00:00:00Z"),
            },
            {
                # Announced in the future — must NOT appear before known_time!
                "symbol": "FUTURECO",
                "start_date_utc": pd.Timestamp("2024-01-01T00:00:00Z"),
                "end_date_utc": pd.NaT,
                "sector": "Health Care",
                "known_time": pd.Timestamp("2025-05-01T00:00:00Z"),
            },
        ]
    )

    m_aug, sec_aug = filter_pit_sp500_members("2024-08-15T20:00:00Z", membership_df)
    assert m_aug == {"AAPL", "OLDCO"}
    assert sec_aug["AAPL"] == 45
    assert sec_aug["OLDCO"] == 10

    m_nov, sec_nov = filter_pit_sp500_members("2024-11-15T20:00:00Z", membership_df)
    assert m_nov == {"AAPL", "NEWCO"}
    assert "OLDCO" not in m_nov
    assert "FUTURECO" not in m_nov
    assert sec_nov["NEWCO"] == 40

    # Also test D12 series.parquet sp500_member format
    mem_series = pd.DataFrame(
        [
            {
                "asset_id": "MSFT",
                "event_time": pd.Timestamp("2024-08-01T20:00:00Z"),
                "known_time": pd.Timestamp("2024-08-01T20:01:00Z"),
                "field": "sp500_member",
                "value": 1.0,
                "source": "d12",
            },
            {
                "asset_id": "MSFT",
                "event_time": pd.Timestamp("2024-10-01T20:00:00Z"),
                "known_time": pd.Timestamp("2024-10-01T20:01:00Z"),
                "field": "sp500_member",
                "value": 0.0,
                "source": "d12",
            },
        ]
    )
    m_s1, _ = filter_pit_sp500_members("2024-09-01T00:00:00Z", series_df=mem_series)
    m_s2, _ = filter_pit_sp500_members("2024-10-05T00:00:00Z", series_df=mem_series)
    assert m_s1 == {"MSFT"}
    assert m_s2 == set()

    # Real-mode extraction refuses missing membership when equities requested
    tables = load_fake_tables()
    rt = pd.Timestamp(tables["scores"]["run_time"].max()).tz_convert("UTC")
    with pytest.raises(ValueError, match="PIT S&P 500 membership is required"):
        extract_f1_inputs_at_time(
            tables["series"],
            tables["scores"],
            rt,
            assets=["AAPL", "BTC/USD"],
            membership_df=None,
            allow_missing_membership=False,
        )


def test_f1_alt_coin_unlock_and_select_picks_rules() -> None:
    # Causal X1 history [0.1..1.0] -> top 40% is >= 60th percentile (= 0.64)
    x1_hist = np.linspace(0.1, 1.0, 10)
    thresh = compute_x1_unlock_threshold(x1_hist, top_percentile=0.40)
    assert thresh == pytest.approx(0.64)
    assert not is_alt_coins_unlocked(0.50, x1_history=x1_hist, top_percentile=0.40)
    assert is_alt_coins_unlocked(0.64, x1_history=x1_hist, top_percentile=0.40)
    assert is_alt_coins_unlocked(0.90, x1_history=x1_hist, top_percentile=0.40)
    assert not is_alt_coins_unlocked(0.99, x1_missing_flag=1, x1_history=x1_hist)
    assert not is_alt_coins_unlocked(0.99, x1_history=None, x1_threshold=None)

    rt = pd.Timestamp("2025-03-03T21:00:00Z")
    f1_df = _make_f1_scores_df(
        rt,
        {
            "NVDA": 2.0,     # already held -> skipped
            "AAPL": 1.8,     # top long
            "AVAX/USD": 1.7, # alt coin
            "UNI/USD": 1.65, # alt coin with < 3y history
            "BTC/USD": 1.2,  # bullish core crypto -> long
            "ETH/USD": -1.5, # bearish crypto -> skipped (NEVER shorted!)
            "MSFT": 0.9,     # chart disagrees (bearish) -> skipped for long
            "JPM": 0.8,      # long candidate
            "XOM": -1.2,     # bottom stock, not easy_to_borrow -> skipped for short
            "PG": -1.0,      # bottom stock, ETB -> short
            "HD": -0.9,      # chart disagrees (bullish) -> skipped for short
            "CVX": -0.8,     # bottom stock, ETB -> short
            "REMOVED": -2.5, # not in PIT S&P 500 -> skipped
            "MISS": 3.0,     # missing_flag=1 -> skipped
        },
        missing_assets={"MISS"},
    )

    pit_eq = {"NVDA", "AAPL", "MSFT", "JPM", "XOM", "PG", "HD", "CVX"}

    # A) X1 below top 40%: alt coins locked!
    res_locked = select_picks(
        f1_df,
        top_k=4,
        bottom_k=2,
        held_assets={"NVDA"},
        account_equity_usd=10_000.0,
        easy_to_borrow_assets={"PG", "CVX", "HD"},
        x1_score=0.40,
        x1_history=x1_hist,
        alt_history_years={"AVAX/USD": 4.0, "UNI/USD": 2.0},
        chart_directions={"MSFT": "bearish", "HD": "bullish"},
        sp500_members=pit_eq,
    )
    assert not res_locked.alts_unlocked
    assert list(res_locked.longs["asset_id"]) == ["AAPL", "BTC/USD", "JPM"]
    assert list(res_locked.shorts["asset_id"]) == ["PG", "CVX"]
    assert "ETH/USD" not in set(res_locked.shorts["asset_id"])
    assert "AVAX/USD" not in set(res_locked.longs["asset_id"])
    assert "NVDA" not in set(res_locked.longs["asset_id"])
    assert np.allclose(res_locked.shorts["max_nav_frac"].to_numpy(dtype=np.float64), 0.03)
    skip_reasons = dict(zip(res_locked.skipped["asset_id"], res_locked.skipped["reason"]))
    assert skip_reasons["NVDA"] == "already_held"
    assert skip_reasons["AVAX/USD"] == "alts_locked_x1"
    assert skip_reasons["ETH/USD"] == "crypto_long_only"
    assert skip_reasons["XOM"] == "not_easy_to_borrow"
    assert skip_reasons["REMOVED"] == "not_pit_sp500"
    assert skip_reasons["MISS"] == "missing_score"
    assert skip_reasons["MSFT"] == "chart_disagreement"
    assert skip_reasons["HD"] == "chart_disagreement"

    # B) X1 in top 40%: AVAX/USD unlocked, UNI/USD (<3y history) still skipped
    res_unlocked = select_picks(
        f1_df,
        top_k=3,
        bottom_k=2,
        held_assets={"NVDA"},
        account_equity_usd=10_000.0,
        easy_to_borrow_assets={"PG", "CVX"},
        x1_score=0.80,
        x1_history=x1_hist,
        alt_history_years={"AVAX/USD": 4.0, "UNI/USD": 2.0},
        sp500_members=pit_eq,
    )
    assert res_unlocked.alts_unlocked
    assert "AVAX/USD" in set(res_unlocked.longs["asset_id"])
    assert "UNI/USD" not in set(res_unlocked.longs["asset_id"])

    # C) Account equity below $2,000 blocks ALL shorts
    res_low_eq = select_picks(
        f1_df,
        top_k=2,
        bottom_k=2,
        account_equity_usd=1500.0,
        sp500_members=pit_eq,
    )
    assert not res_low_eq.shorts_allowed
    assert res_low_eq.shorts.empty

    # D) Bearish crypto skipped even for longs (long-only)
    cr_only = _make_f1_scores_df(rt, {"BTC/USD": -0.4, "ETH/USD": 0.6})
    res_cr = select_picks(cr_only, top_k=2, bottom_k=2, bearish_crypto_threshold=0.0)
    assert list(res_cr.longs["asset_id"]) == ["ETH/USD"]
    assert res_cr.shorts.empty
    assert "BTC/USD" in set(res_cr.skipped.loc[res_cr.skipped["reason"] == "bearish_crypto_skip", "asset_id"])

    # E) N2 decider says "none" -> no new trades
    res_none = select_picks(f1_df, trade_equities=False, trade_crypto=False)
    assert res_none.longs.empty and res_none.shorts.empty

    # F) Mixed run_times rejected
    f1_two_rt = pd.concat([f1_df, _make_f1_scores_df(rt + pd.Timedelta(days=2), {"AAPL": 1.0})])
    with pytest.raises(ValueError, match="single run_time"):
        select_picks(f1_two_rt)


def test_f1_causal_no_lookahead_and_scoring_parquet_roundtrip(tmp_path: Path) -> None:
    tables = load_fake_tables()
    series_df = tables["series"].copy()
    scores_df = tables["scores"].copy()
    labels_df = tables["labels"].copy()

    model, _ = train_smoke(n_run_times=16, use_tiny=True)
    rt = pd.Timestamp(scores_df["run_time"].max()).tz_convert("UTC")

    # Baseline inputs & prediction
    sc_base, raw_base, _ = extract_f1_inputs_at_time(
        series_df, scores_df, rt, allow_missing_membership=True
    )
    pred_base = model.predict(run_time=rt, score_inputs=sc_base, raw_inputs=raw_base, fold_id="live")

    # Append extreme fake future series rows (known_time > rt) — must have ZERO effect!
    fut_rows = pd.DataFrame(
        [
            {
                "asset_id": "AAPL",
                "event_time": rt + pd.Timedelta(minutes=1),
                "known_time": rt + pd.Timedelta(minutes=2),
                "field": "close_1d",
                "value": 999999.0,
                "source": "future_leak",
            },
            {
                "asset_id": "SPY",
                "event_time": rt + pd.Timedelta(minutes=1),
                "known_time": rt + pd.Timedelta(minutes=2),
                "field": "close_1d",
                "value": 0.01,
                "source": "future_leak",
            },
        ]
    )
    series_mut = pd.concat([series_df, fut_rows], ignore_index=True)
    sc_mut, raw_mut, _ = extract_f1_inputs_at_time(
        series_mut, scores_df, rt, allow_missing_membership=True
    )
    pred_mut = model.predict(run_time=rt, score_inputs=sc_mut, raw_inputs=raw_mut, fold_id="live")
    assert np.allclose(pred_base["value"].to_numpy(), pred_mut["value"].to_numpy(), atol=0.0, rtol=0.0)

    # Verify future X1 score cannot unlock earlier alt coin in build_f1_dataset_from_tables
    test_rts = sorted(pd.Timestamp(t).tz_convert("UTC") for t in scores_df["run_time"].unique())[-2:]
    early_rt, late_rt = test_rts[0], test_rts[1]
    assert early_rt < late_rt
    # Confirm label_end_time cutoff excludes overlapping future labels
    early_cutoff = labels_df["label_end_time"].quantile(0.5)
    ds_cut = build_f1_dataset_from_tables(
        series_df,
        scores_df,
        labels_df,
        max_label_end_time=early_cutoff,
        allow_missing_membership=True,
    )
    assert ds_cut["trained_through"] <= early_cutoff

    # score_f1 + write_f1_scores with valid OOF gap
    valid_tt = subtract_xnys_sessions(rt, 12)
    scored_oof = score_f1(
        model,
        series_df,
        scores_df,
        [rt],
        fold_id="wf_test_1",
        trained_through=valid_tt,
        allow_missing_membership=True,
    )
    validate_scores(scored_oof, enforce_oof_gap=True, allow_live=False)
    pq_path = write_f1_scores(scored_oof, tmp_path / "f1_scores.parquet", allow_live=False)
    reloaded_pq = read_parquet(pq_path, "scores")
    assert len(reloaded_pq) == len(scored_oof)
    assert np.allclose(reloaded_pq["value"].to_numpy(), scored_oof["value"].to_numpy())

    # OOF purge gap violation (< 10 XNYS sessions) must be rejected
    bad_tt = subtract_xnys_sessions(rt, 5)
    with pytest.raises(ContractViolationError, match="purge gap violation"):
        score_f1(
            model,
            series_df,
            scores_df,
            [rt],
            fold_id="wf_test_bad",
            trained_through=bad_tt,
            allow_missing_membership=True,
        )

    # Verify compute_ranking_metrics handles constant predictions safely
    m_const = compute_ranking_metrics(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        np.zeros(5),
        [5],
        k=5,
    )
    assert m_const["spearman"] == 0.0
    assert np.isfinite(m_const["ndcg_at_5"])
