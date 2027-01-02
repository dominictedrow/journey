"""Comprehensive tests for Wave 1 Task M11 — Model F2 (Investment amount: SAC & PPO)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts.schemas import SCORES_COLUMNS
from contracts.validators import validate_scores
from contracts.wiring import WIRING_TABLE
from src.backtest.simulator import (
    PortfolioSimulator,
    compute_day14_exit_time,
    compute_starting_exit_levels,
)
from src.lock import DataGateLockedError, enforce_cpu_when_locked
from src.models.f2 import (
    F2_RAW_INPUT_KEYS,
    F2_UPSTREAM_MODELS,
    F2EnvConfig,
    F2InvestmentAmountModel,
    F2PortfolioEnv,
    F2StepSnapshot,
    ReplayBuffer,
    compute_obs_dim,
    encode_f2_observation,
    extract_f2_inputs_at_time,
    load_f2_config,
    project_allocations,
    score_f2,
    train_real,
    train_smoke,
)
from src.models.f2.train import main as train_main
from tests.fake_data.loader import load_fake_tables


def _make_full_score_inputs(
    rt: pd.Timestamp,
    *,
    tt: pd.Timestamp | None = None,
    f1_rows: list[tuple[str, float, int]] | None = None,
    eq_prob: float = 0.8,
    cr_prob: float = 0.8,
    x1_val: float = 1.0,
    x1_missing: int = 0,
    all_missing: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build a valid dict containing ALL 16 upstream score models for F2."""
    tt_ts = tt if tt is not None else (rt - pd.Timedelta(days=25))
    out: dict[str, pd.DataFrame] = {}
    for mid in F2_UPSTREAM_MODELS:
        spec = WIRING_TABLE[mid]
        rows = []
        if mid == "F1":
            picks = f1_rows if f1_rows is not None else [
                ("AAPL", 1.5, 0),
                ("MSFT", 0.9, 0),
                ("TSLA", -1.2, 0),
                ("BTC/USD", 1.1, 0),
                ("ETH/USD", -0.8, 0),
            ]
            for aid, val, mf in picks:
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "F1",
                        "output_name": "rank_score",
                        "asset_id": aid,
                        "value": float(val),
                        "missing_flag": np.int8(1 if all_missing else mf),
                        "fold_id": "wf_test",
                        "trained_through": tt_ts,
                    }
                )
        else:
            for oname in spec.output_names:
                val = 0.25
                mf = 1 if all_missing else 0
                if mid == "N2" and oname == "trade_equities_prob":
                    val = eq_prob
                elif mid == "N2" and oname == "trade_crypto_prob":
                    val = cr_prob
                elif mid == "X1" and oname == "crypto_macro_risk":
                    val = x1_val
                    mf = 1 if all_missing else x1_missing
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": mid,
                        "output_name": oname,
                        "asset_id": "SPY" if mid not in ("P3", "X1", "N4", "N6") else "BTC/USD",
                        "value": float(val),
                        "missing_flag": np.int8(mf),
                        "fold_id": "wf_test",
                        "trained_through": tt_ts,
                    }
                )
        out[mid] = pd.DataFrame(rows)
    return out


def _make_raw_inputs(
    *,
    sp500_change: dict[str, float] | float | None = None,
    cash: float | dict[str, float] | None = 100_000.0,
    open_positions: list[dict] | None = None,
) -> dict[str, object]:
    return {
        "sp500_change": sp500_change if sp500_change is not None else {"ret_1d": 0.005, "ret_5d": 0.015, "ret_20d": 0.04},
        "cash": cash,
        "open_positions": open_positions if open_positions is not None else [],
    }


def _build_synthetic_bandit_env(
    *,
    algorithm: str = "sac",
    n_steps: int = 32,
    seed: int = 7,
) -> tuple[F2PortfolioEnv, np.ndarray]:
    """Create a 32-step deterministic fake env with clear directional signal for learning tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-03-04", periods=n_steps + 3, tz="UTC") + pd.Timedelta(hours=21)
    # 4 assets: 2 equities (can long/short), 1 bullish/bearish crypto, 1 extra equity
    assets = ["AAPL", "TSLA", "NVDA", "BTC/USD"]
    prices: dict[str, float] = {a: 100.0 for a in assets}
    bar_rows: list[dict] = []
    snapshots: list[F2StepSnapshot] = []

    # Pre-generate signals at each step that strictly correlate with the NEXT bar return
    signals = np.zeros((n_steps, len(assets)), dtype=np.float64)
    for t in range(n_steps):
        sigs = rng.choice([-1.5, 1.5], size=len(assets))
        signals[t] = sigs

    for i, ts in enumerate(dates):
        for j, aid in enumerate(assets):
            p_open = prices[aid]
            if 1 <= i <= n_steps:
                # Bar i realizes the signal from step i-1 (strong clean drift so RL learns quickly)
                drift = 0.018 * np.sign(signals[i - 1, j])
            else:
                drift = 0.0
            p_close = max(10.0, p_open * (1.0 + drift))
            p_high = max(p_open, p_close) * 1.002
            p_low = min(p_open, p_close) * 0.998
            bar_rows.append(
                {
                    "asset_id": aid,
                    "timestamp": ts,
                    "open": p_open,
                    "high": p_high,
                    "low": p_low,
                    "close": p_close,
                }
            )
            prices[aid] = p_close

        if i < n_steps:
            rt = ts - pd.Timedelta(hours=1)
            f1_rows = [(assets[j], float(signals[i, j]), 0) for j in range(len(assets))]
            score_in = _make_full_score_inputs(rt, f1_rows=f1_rows, x1_val=1.0)
            snapshots.append(
                F2StepSnapshot(
                    run_time=rt,
                    entry_time=ts,
                    score_inputs=score_in,
                    sp500_change={"ret_1d": 0.002, "ret_5d": 0.01, "ret_20d": 0.02},
                    daily_vols={a: 0.05 for a in assets},
                    alts_unlocked_override=True,
                )
            )

    bars_df = pd.DataFrame(bar_rows)
    cfg = load_f2_config(tiny=True, algorithm=algorithm)
    cfg["max_picks"] = 4
    cfg["sizing"]["max_single_long_nav_frac"] = 0.25
    env_cfg = F2EnvConfig.from_configs(cfg)
    env_cfg.reward_turnover_penalty = 0.001
    env = F2PortfolioEnv(snapshots, bars_df, env_config=env_cfg, f2_config=cfg)
    return env, signals


def _make_32_fake_transitions(obs_dim: int, act_dim: int, seed: int = 123) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 32
    obs = rng.normal(0.0, 1.0, size=(n, obs_dim)).astype(np.float32)
    next_obs = rng.normal(0.0, 1.0, size=(n, obs_dim)).astype(np.float32)
    # Two contrasting actions per 16 states so critic learns action-dependent Q values
    target_dir = np.sign(rng.normal(0.0, 1.0, size=(n, act_dim))).astype(np.float32)
    actions = np.clip(target_dir * rng.uniform(0.3, 0.95, size=(n, act_dim)), -0.95, 0.95).astype(np.float32)
    rewards = (np.sum(obs[:, :act_dim] * actions, axis=1) * 2.0 + 0.5).astype(np.float32)
    dones = np.ones(n, dtype=np.float32)  # contextual bandit / terminal transitions for exact Q regression
    return {
        "obs": obs,
        "actions": actions,
        "rewards": rewards,
        "next_obs": next_obs,
        "dones": dones,
    }


def test_exact_wiring_validation_and_schema() -> None:
    assert len(F2_UPSTREAM_MODELS) == 16
    assert set(F2_UPSTREAM_MODELS) == set(WIRING_TABLE["F2"].upstream_scores)
    assert set(F2_RAW_INPUT_KEYS) == {"sp500_change", "cash", "open_positions"}

    cfg = load_f2_config(tiny=True, algorithm="sac")
    model = F2InvestmentAmountModel(config=cfg)
    obs_dim = compute_obs_dim(model.max_picks)
    trans = _make_32_fake_transitions(obs_dim, model.max_picks)
    model.fit_smoke({"transitions": trans})

    rt = pd.Timestamp("2025-01-15T21:00:00Z")
    tt = rt - pd.Timedelta(days=30)
    score_in = _make_full_score_inputs(rt, tt=tt)
    raw_in = _make_raw_inputs()

    df = model.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="wf_1", trained_through=tt)
    assert list(df.columns) == list(SCORES_COLUMNS)
    validate_scores(df, enforce_oof_gap=True, allow_live=False)
    assert set(df["model_id"]) == {"F2"}
    assert set(df["output_name"]) == {"target_dollars"}
    assert "CASH" in set(df["asset_id"])
    expected_assets = {"AAPL", "MSFT", "TSLA", "BTC/USD", "ETH/USD", "CASH"}
    assert set(df["asset_id"]) == expected_assets

    # Reject unlisted upstream score (O1 is downstream, NOT wired to F2)
    bad_scores = dict(score_in)
    bad_scores["O1"] = pd.DataFrame()
    with pytest.raises(ValueError, match="unexpected upstream score"):
        model.predict(run_time=rt, score_inputs=bad_scores, raw_inputs=raw_in)

    # Reject unlisted raw input
    bad_raw = dict(raw_in)
    bad_raw["asset_candles"] = pd.DataFrame()
    with pytest.raises(ValueError, match="unexpected raw input"):
        model.predict(run_time=rt, score_inputs=score_in, raw_inputs=bad_raw)

    # Reject missing required upstream score
    missing_scores = dict(score_in)
    del missing_scores["X4"]
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs=missing_scores, raw_inputs=raw_in)

    # Reject missing required raw input
    missing_raw = dict(raw_in)
    del missing_raw["open_positions"]
    with pytest.raises(ValueError, match="Missing required wiring inputs"):
        model.predict(run_time=rt, score_inputs=score_in, raw_inputs=missing_raw)


@pytest.mark.parametrize("algorithm", ["sac", "ppo"])
def test_memorizes_32_transitions_critic_mse_drops(algorithm: str) -> None:
    cfg = load_f2_config(tiny=True, algorithm=algorithm)
    if algorithm == "sac":
        cfg["sac"]["total_env_steps"] = 250
        cfg["sac"]["batch_size"] = 32
    else:
        cfg["ppo"]["n_offline_rounds"] = 35
        cfg["ppo"]["ppo_epochs"] = 4
        cfg["ppo"]["batch_size"] = 32
        cfg["ppo"]["critic_lr"] = 1.0e-2
    model = F2InvestmentAmountModel(config=cfg)
    obs_dim = compute_obs_dim(model.max_picks)
    trans = _make_32_fake_transitions(obs_dim, model.max_picks, seed=42)

    metrics = model.fit_smoke({"transitions": trans})
    assert metrics["init_critic_loss"] > 0.0
    assert metrics["final_critic_loss"] < metrics["init_critic_loss"] * 0.25, (
        f"{algorithm} critic MSE did not drop sharply: {metrics}"
    )


@pytest.mark.parametrize("algorithm", ["sac", "ppo"])
def test_learns_higher_reward_sizing_on_32_state_env(algorithm: str) -> None:
    env, _ = _build_synthetic_bandit_env(algorithm=algorithm, n_steps=32, seed=11)
    cfg = env.f2_config
    if algorithm == "sac":
        cfg["sac"]["hidden_dims"] = [64, 64]
        cfg["sac"]["total_env_steps"] = 288
        cfg["sac"]["warmup_steps"] = 32
        cfg["sac"]["updates_per_step"] = 3
        cfg["sac"]["batch_size"] = 32
        cfg["sac"]["actor_lr"] = 5.0e-3
        cfg["sac"]["critic_lr"] = 5.0e-3
        cfg["sac"]["seed"] = 7
    else:
        cfg["ppo"]["hidden_dims"] = [64, 64]
        cfg["ppo"]["total_env_steps"] = 768
        cfg["ppo"]["rollout_steps"] = 64
        cfg["ppo"]["ppo_epochs"] = 8
        cfg["ppo"]["batch_size"] = 32
        cfg["ppo"]["actor_lr"] = 5.0e-3
        cfg["ppo"]["critic_lr"] = 8.0e-3
        cfg["ppo"]["entropy_coef"] = 0.005
        cfg["ppo"]["seed"] = 7

    model = F2InvestmentAmountModel(config=cfg)
    metrics = model.fit_smoke({"env": env})
    assert np.isfinite(metrics["final_mean_reward"])
    assert metrics["final_mean_reward"] > metrics["random_mean_reward"], (
        f"{algorithm} failed to beat random policy: {metrics}"
    )
    assert metrics["final_mean_reward"] > metrics["init_mean_reward"], (
        f"{algorithm} failed to improve over untrained policy: {metrics}"
    )


def test_missing_values_and_skipped_branches_produce_finite_outputs() -> None:
    cfg = load_f2_config(tiny=True, algorithm="sac")
    cfg["sac"]["total_env_steps"] = 4
    model = F2InvestmentAmountModel(config=cfg)
    obs_dim = compute_obs_dim(model.max_picks)
    model.fit_smoke({"transitions": _make_32_fake_transitions(obs_dim, model.max_picks)})

    rt = pd.Timestamp("2025-01-15T21:00:00Z")
    tt = rt - pd.Timedelta(days=30)

    # Case 1: Every upstream model missing (missing_flag=1), raw inputs None / NaN
    all_miss_scores = _make_full_score_inputs(rt, tt=tt, all_missing=True)
    raw_none = {"sp500_change": float("nan"), "cash": None, "open_positions": None}
    df_miss = model.predict(run_time=rt, score_inputs=all_miss_scores, raw_inputs=raw_none, fold_id="wf_1", trained_through=tt)
    validate_scores(df_miss, enforce_oof_gap=True, allow_live=False)
    assert np.all(np.isfinite(df_miss["value"].to_numpy()))
    picks_miss = df_miss.loc[df_miss["asset_id"] != "CASH"]
    assert (picks_miss["value"] == 0.0).all()
    assert (picks_miss["missing_flag"] == 1).all()
    expected_default_cash = float(model.config["sizing"]["default_initial_equity"])
    assert float(df_miss.loc[df_miss["asset_id"] == "CASH", "value"].iloc[0]) == pytest.approx(expected_default_cash)

    # Case 2: N2 disables equities only -> equity picks 0 & missing_flag=1, crypto remains valid
    eq_off_scores = _make_full_score_inputs(rt, tt=tt, eq_prob=0.1, cr_prob=0.9, x1_val=1.0)
    df_eq_off = model.predict(run_time=rt, score_inputs=eq_off_scores, raw_inputs=_make_raw_inputs(), fold_id="wf_1", trained_through=tt)
    validate_scores(df_eq_off, enforce_oof_gap=True, allow_live=False)
    eq_rows = df_eq_off.loc[df_eq_off["asset_id"].isin(["AAPL", "MSFT", "TSLA"])]
    assert (eq_rows["value"] == 0.0).all()
    assert (eq_rows["missing_flag"] == 1).all()

    # Case 3: N2 disables both ("none") -> zero trades, full cash preserved
    both_off = _make_full_score_inputs(rt, tt=tt, eq_prob=0.0, cr_prob=0.0)
    df_none = model.predict(run_time=rt, score_inputs=both_off, raw_inputs=_make_raw_inputs(cash=50_000.0), fold_id="wf_1", trained_through=tt)
    assert (df_none.loc[df_none["asset_id"] != "CASH", "value"] == 0.0).all()
    assert float(df_none.loc[df_none["asset_id"] == "CASH", "value"].iloc[0]) == pytest.approx(50_000.0)

    # Case 4: NaN/Inf upstream values, locked alt coins, already-held asset, overflow beyond max_picks
    f1_many = [
        ("AAPL", 2.0, 0),       # held -> 0
        ("NVDA", float("nan"), 0),  # nan -> missing_flag=1, 0
        ("AVAX/USD", 1.8, 0),   # alt locked (x1_missing=1) -> 0
        ("BTC/USD", 1.5, 0),
        ("ETH/USD", 1.2, 0),
        ("MSFT", 1.0, 0),
        ("GOOGL", 0.9, 0),
        ("AMZN", 0.8, 0),
    ]
    edge_scores = _make_full_score_inputs(rt, tt=tt, f1_rows=f1_many, x1_missing=1)
    edge_scores["P1"] = pd.DataFrame(
        [
            {
                "run_time": rt,
                "model_id": "P1",
                "output_name": "sp500_score",
                "asset_id": "SPY",
                "value": float("inf"),
                "missing_flag": np.int8(0),
                "fold_id": "wf_test",
                "trained_through": tt,
            }
        ]
    )
    raw_held = _make_raw_inputs(
        cash=80_000.0,
        open_positions=[{"asset_id": "AAPL", "direction": "long", "market_value": 20_000.0}],
    )
    df_edge = model.predict(run_time=rt, score_inputs=edge_scores, raw_inputs=raw_held, fold_id="wf_1", trained_through=tt)
    validate_scores(df_edge, enforce_oof_gap=True, allow_live=False)
    assert np.all(np.isfinite(df_edge["value"].to_numpy()))
    by_id = df_edge.set_index("asset_id")["value"].to_dict()
    assert by_id["AAPL"] == 0.0
    assert by_id["NVDA"] == 0.0
    assert by_id["AVAX/USD"] == 0.0
    # Overflow assets still emitted with 0.0
    assert len(df_edge) == len(f1_many) + 1


def test_short_cap_equity_floor_crypto_long_only_and_cash_identity() -> None:
    cfg = load_f2_config(tiny=False)
    cfg["max_picks"] = 5
    f1_rows = [
        ("AAPL", 2.0, 0),      # equity long
        ("TSLA", -2.0, 0),     # equity short ETB
        ("GME", -1.8, 0),      # equity short NOT ETB
        ("BTC/USD", 1.5, 0),   # bullish crypto (negative action must clamp to 0)
        ("ETH/USD", -1.5, 0),  # bearish crypto (positive action must clamp to 0)
    ]
    rt = pd.Timestamp("2025-01-15T21:00:00Z")
    score_in = _make_full_score_inputs(rt, f1_rows=f1_rows, x1_val=1.0)

    # Normal equity account ($100,000), short_margin_requirement=1.0
    raw_in = _make_raw_inputs(cash=100_000.0, open_positions=[])
    _, slots, pf, _ = encode_f2_observation(
        score_in,
        raw_in,
        max_picks=5,
        config=cfg,
        easy_to_borrow_assets={"AAPL", "TSLA", "BTC/USD", "ETH/USD"},
    )
    # Build actions aligned with sorted slot order
    act_map = {
        "AAPL": 1.0,
        "TSLA": -1.0,
        "GME": -1.0,
        "BTC/USD": -1.0,  # attempt to short bullish crypto -> MUST be 0
        "ETH/USD": 1.0,   # attempt to buy bearish crypto -> MUST be 0
    }
    raw_action = np.array([act_map[s.asset_id] for s in slots], dtype=np.float64)
    dollars, summary = project_allocations(raw_action, slots, pf, config=cfg)
    d_map = {s.asset_id: float(u) for s, u in zip(slots, dollars)}

    max_long_usd = float(cfg["sizing"]["max_single_long_nav_frac"]) * 100_000.0
    assert d_map["AAPL"] == pytest.approx(max_long_usd)
    assert d_map["TSLA"] < 0.0
    assert abs(d_map["TSLA"]) <= 0.03 * 100_000.0 + 1e-9
    assert d_map["TSLA"] == pytest.approx(-3_000.0, abs=1e-6)
    assert d_map["GME"] == 0.0      # non-ETB blocked
    assert d_map["BTC/USD"] == 0.0  # crypto short blocked
    assert d_map["ETH/USD"] == 0.0  # bearish crypto skipped
    # Exact flat accounting identity: sum(signed_dollars) + projected_cash == nav
    assert float(np.sum(dollars)) + summary["projected_cash"] == pytest.approx(pf.nav, abs=1e-9)

    # Below $2,000 minimum equity floor -> ALL shorts blocked!
    raw_small = _make_raw_inputs(cash=1_999.0, open_positions=[])
    _, slots_s, pf_s, _ = encode_f2_observation(score_in, raw_small, max_picks=5, config=cfg)
    raw_act_s = np.array([act_map[s.asset_id] for s in slots_s], dtype=np.float64)
    dollars_s, summary_s = project_allocations(raw_act_s, slots_s, pf_s, config=cfg)
    assert np.all(dollars_s >= 0.0)  # zero shorts below $2,000
    assert float(np.sum(dollars_s)) + summary_s["projected_cash"] == pytest.approx(pf_s.nav, abs=1e-9)

    # Overlapping positions + short_margin_requirement=1.5 accounting identity
    cfg_margin = load_f2_config(tiny=False)
    cfg_margin["max_picks"] = 5
    cfg_margin["sizing"]["short_margin_requirement"] = 1.5
    raw_ov = _make_raw_inputs(
        cash=110_000.0,
        open_positions=[
            {"asset_id": "MSFT", "direction": "long", "market_value": 15_000.0},
            {"asset_id": "NVDA", "direction": "short", "market_value": 10_000.0, "accrued_borrow": 50.0},
        ],
    )
    _, slots_m, pf_m, _ = encode_f2_observation(score_in, raw_ov, max_picks=5, config=cfg_margin)
    raw_act_m = np.array([act_map[s.asset_id] for s in slots_m], dtype=np.float64)
    dollars_m, summary_m = project_allocations(raw_act_m, slots_m, pf_m, config=cfg_margin)
    expected_nav = 110_000.0 + 15_000.0 - 10_000.0 - 50.0
    assert pf_m.nav == pytest.approx(expected_nav)
    reconciled_nav = (
        summary_m["projected_cash"]
        + pf_m.existing_long_mv
        + summary_m["new_long_dollars"]
        - pf_m.existing_short_mv
        - summary_m["new_short_dollars"]
        - pf_m.accrued_borrow
    )
    assert reconciled_nav == pytest.approx(expected_nav, abs=1e-9)
    assert abs(dollars_m[[s.asset_id for s in slots_m].index("TSLA")]) <= 0.03 * expected_nav + 1e-9


@pytest.mark.parametrize("algorithm", ["sac", "ppo"])
def test_save_and_reload_exact_match(tmp_path: Path, algorithm: str) -> None:
    cfg = load_f2_config(tiny=True, algorithm=algorithm)
    if algorithm == "sac":
        cfg["sac"]["total_env_steps"] = 12
    else:
        cfg["ppo"]["n_offline_rounds"] = 2
        cfg["ppo"]["ppo_epochs"] = 2
    model = F2InvestmentAmountModel(config=cfg)
    obs_dim = compute_obs_dim(model.max_picks)
    model.fit_smoke({"transitions": _make_32_fake_transitions(obs_dim, model.max_picks)})
    model.trained_through = pd.Timestamp("2024-12-01T21:00:00Z")

    save_dir = model.save(tmp_path / f"f2_{algorithm}")
    assert (save_dir / "weights.pt").is_file()
    assert (save_dir / "metadata.json").is_file()

    reloaded = F2InvestmentAmountModel.load(save_dir, device="cpu")
    rt = pd.Timestamp("2025-01-15T21:00:00Z")
    score_in = _make_full_score_inputs(rt)
    raw_in = _make_raw_inputs(cash=100_000.0)

    out_a = model.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="wf_1")
    out_b = reloaded.predict(run_time=rt, score_inputs=score_in, raw_inputs=raw_in, fold_id="wf_1")
    pd.testing.assert_frame_equal(
        out_a.drop(columns=["value"]),
        out_b.drop(columns=["value"]),
    )
    assert np.allclose(out_a["value"].to_numpy(), out_b["value"].to_numpy(), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("algorithm", ["sac", "ppo"])
def test_smoke_on_fake_data_cpu_and_score_f2(tmp_path: Path, algorithm: str) -> None:
    model, metrics = train_smoke(algorithm=algorithm, out_dir=tmp_path / f"smoke_{algorithm}", n_steps=16)
    assert metrics["n_params"] > 0
    assert np.isfinite(metrics["final_mean_reward"])
    assert model.agent is not None
    assert model.agent.device.type == "cpu"

    # Also test ReplayBuffer contract basics
    rb = ReplayBuffer(capacity=8, obs_dim=4, act_dim=2)
    rb.add(np.zeros(4), np.ones(2), 1.0, np.zeros(4), False)
    assert len(rb) == 1

    tables = load_fake_tables()
    run_times = sorted(tables["scores"]["run_time"].unique())[-3:]
    scored = score_f2(
        model,
        tables["series"],
        tables["scores"],
        run_times,
        cash_by_time={rt: 100_000.0 for rt in run_times},
        fold_id="wf_fake_eval",
        trained_through=run_times[0] - pd.Timedelta(days=25),
        enforce_oof_gap=True,
    )
    validate_scores(scored, enforce_oof_gap=True, allow_live=False)
    assert set(scored["model_id"]) == {"F2"}
    assert set(scored["output_name"]) == {"target_dollars"}
    assert (scored["asset_id"] == "CASH").sum() == len(run_times)


def test_env_matches_portfolio_simulator_to_the_cent() -> None:
    # Build overlapping multi-asset episode covering:
    #   - Equity long hitting gap-up TP
    #   - Equity short hitting Day-14 XNYS rollback exit (or close)
    #   - Crypto long hitting intrabar SL
    #   - 2.8x/1.4x daily vol starting exit levels
    # Verify exact cent-level equivalence against PortfolioSimulator.run()!
    dates = pd.bdate_range("2025-01-06", periods=16, tz="UTC") + pd.Timedelta(hours=21)
    rows: list[dict] = []

    # AAPL long @ 100, vol=0.02 -> TP=105.6, SL=97.2; gaps up through TP on bar 3 open=107.0
    for i, ts in enumerate(dates):
        if i == 0:
            o, h, lo, c = 100.0, 101.0, 99.0, 100.5
        elif i == 3:
            o, h, lo, c = 107.0, 108.0, 106.0, 107.5
        else:
            o, h, lo, c = 100.5 + 0.1 * i, 101.5 + 0.1 * i, 99.5 + 0.1 * i, 100.8 + 0.1 * i
        rows.append({"asset_id": "AAPL", "timestamp": ts, "open": o, "high": h, "low": lo, "close": c})

    # TSLA short @ 200, vol=0.02 -> TP=188.8, SL=205.6; drifts gently to Day-14 exit
    for i, ts in enumerate(dates):
        p = 200.0 - 0.3 * i
        rows.append({"asset_id": "TSLA", "timestamp": ts, "open": p, "high": p + 1.0, "low": p - 1.0, "close": p - 0.1})

    # BTC/USD long @ 50000, vol=0.03 -> TP=54200, SL=47900; hits both SL and TP on bar 2 (SL-first!)
    for i, ts in enumerate(dates):
        if i == 2:
            o, h, lo, c = 50000.0, 55000.0, 47000.0, 51000.0
        else:
            o, h, lo, c = 50000.0, 50500.0, 49500.0, 50100.0
        rows.append({"asset_id": "BTC/USD", "timestamp": ts, "open": o, "high": h, "low": lo, "close": c})

    bars_df = pd.DataFrame(rows)
    cfg = load_f2_config(tiny=False)
    cfg["max_picks"] = 3
    env_cfg = F2EnvConfig.from_configs(cfg)

    snap0 = F2StepSnapshot(
        run_time=dates[0] - pd.Timedelta(hours=1),
        entry_time=dates[0],
        score_inputs=_make_full_score_inputs(
            dates[0] - pd.Timedelta(hours=1),
            f1_rows=[("AAPL", 1.5, 0), ("TSLA", -1.5, 0), ("BTC/USD", 1.2, 0)],
            x1_val=1.0,
        ),
        sp500_change={"ret_1d": 0.0, "ret_5d": 0.0, "ret_20d": 0.0},
        daily_vols={"AAPL": 0.02, "TSLA": 0.02, "BTC/USD": 0.03},
    )
    snap1 = F2StepSnapshot(
        run_time=dates[4] - pd.Timedelta(hours=1),
        entry_time=dates[4],
        score_inputs=_make_full_score_inputs(
            dates[4] - pd.Timedelta(hours=1),
            f1_rows=[("AAPL", 1.0, 0), ("TSLA", -1.0, 0), ("BTC/USD", 1.0, 0)],
            x1_val=1.0,
        ),
        sp500_change={"ret_1d": 0.0, "ret_5d": 0.0, "ret_20d": 0.0},
        daily_vols={"AAPL": 0.02, "TSLA": 0.02, "BTC/USD": 0.03},
    )

    # Confirm starting exit level math matches simulator helper
    tp_aapl, sl_aapl = compute_starting_exit_levels(100.0, 0.02, "long")
    assert tp_aapl == pytest.approx(105.6)
    assert sl_aapl == pytest.approx(97.2)
    day14_eq, _ = compute_day14_exit_time(dates[0], "equity", 14)
    assert day14_eq > dates[0]

    env = F2PortfolioEnv([snap0, snap1], bars_df, env_config=env_cfg, f2_config=cfg)
    env.reset()
    # Step 0: long AAPL (+0.8), short TSLA (-1.0), long BTC/USD (+0.5)
    act0 = np.array([0.8, -1.0, 0.5], dtype=np.float32)  # sorted by |score|: AAPL(1.5), TSLA(-1.5), BTC/USD(1.2)
    _, r0, done0, _, _ = env.step(act0)
    assert not done0 and np.isfinite(r0)
    # Step 1: hold / try re-entering TSLA (already held -> skipped!)
    act1 = np.array([0.0, -0.5, 0.0], dtype=np.float32)
    _, r1, done1, _, _ = env.step(act1)
    assert done1 and np.isfinite(r1)

    # Replay exact submitted orders through official PortfolioSimulator
    sim = PortfolioSimulator(env_cfg.to_simulator_config())
    sim_res = sim.run(env.submitted_orders, bars_df)

    assert len(env.trades) == len(sim_res.trades) == 3
    assert env.equity == pytest.approx(sim_res.metrics.final_equity, abs=1e-2)
    env_by_id = {t.order_id: t for t in env.trades}
    sim_by_id = {t.order_id: t for t in sim_res.trades}
    for oid in env_by_id:
        assert env_by_id[oid].exit_reason == sim_by_id[oid].exit_reason
        assert env_by_id[oid].is_gap_fill == sim_by_id[oid].is_gap_fill
        assert env_by_id[oid].net_pnl == pytest.approx(sim_by_id[oid].net_pnl, abs=1e-2)
    # Confirm BTC/USD ambiguous bar resolved conservatively to stop_loss
    btc_trade = next(t for t in env.trades if t.asset_id == "BTC/USD")
    assert btc_trade.exit_reason == "stop_loss"
    # Confirm AAPL gap-up resolved as gap fill at open=107.0
    aapl_trade = next(t for t in env.trades if t.asset_id == "AAPL")
    assert aapl_trade.exit_reason == "take_profit" and aapl_trade.is_gap_fill


def test_training_lock_and_gpu_blocked_before_gate(tmp_path: Path) -> None:
    fake_gate = tmp_path / "unsigned_gate.json"
    fake_gate.write_text('{"signed_by": "", "signed_date": "", "datasets": {}}', encoding="utf-8")

    with pytest.raises(DataGateLockedError):
        train_real(gate_path=fake_gate)

    with pytest.raises(DataGateLockedError):
        train_main([])

    model = F2InvestmentAmountModel(config=load_f2_config(tiny=True))
    with pytest.raises(DataGateLockedError):
        model.fit({"transitions": _make_32_fake_transitions(compute_obs_dim(model.max_picks), model.max_picks)}, gate_path=fake_gate)

    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda", gate_path=fake_gate)


def test_extract_f2_inputs_pit_no_future_leak() -> None:
    tables = load_fake_tables()
    rt = sorted(tables["scores"]["run_time"].unique())[2]
    series_df = tables["series"].copy()
    # Inject a huge future SPY row whose event_time is BEFORE rt but known_time is strictly AFTER rt
    future_row = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "event_time": rt - pd.Timedelta(hours=1),
                "known_time": rt + pd.Timedelta(days=2),
                "field": "close_1d",
                "value": 9_999_999.0,
                "source": "leak_probe",
            }
        ]
    )
    series_with_future = pd.concat([series_df, future_row], ignore_index=True)

    sc_clean, raw_clean, _ = extract_f2_inputs_at_time(
        series_df, tables["scores"], rt, cash=100_000.0, open_positions=[], enforce_oof_gap=True
    )
    sc_fut, raw_fut, _ = extract_f2_inputs_at_time(
        series_with_future, tables["scores"], rt, cash=100_000.0, open_positions=[], enforce_oof_gap=True
    )
    assert set(sc_clean.keys()) == set(WIRING_TABLE["F2"].upstream_scores)
    assert set(raw_clean.keys()) == set(WIRING_TABLE["F2"].raw_inputs)
    assert raw_clean["sp500_change"] == raw_fut["sp500_change"]
    assert set(sc_clean.keys()) == set(sc_fut.keys())
