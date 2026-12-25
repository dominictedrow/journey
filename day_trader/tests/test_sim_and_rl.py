"""Tests for Queue-Reactive Futures Simulator, EVT-GPD CVaR, Stage 1 IQL & Stage 2 IQN-CVaR-PPO."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from dt.common.calendar import ET
from dt.common.config import GraphormerCfg, load_settings
from dt.common.schemas import OrderMode, OrderTicket
from dt.models.graphormer import GrandOrderGenGraphormer, GraphBatch
from dt.rl import (
    IqlWarmstartTrainer,
    IqnCvarPpoTrainer,
    OfflineTransitionBatch,
    RolloutBatch,
    estimate_evt_gpd_cvar,
    expectile_loss,
    quantile_huber_loss,
)
from dt.sim import QueueReactiveFuturesEnv, SimBar


def _small_graphormer_cfg() -> GraphormerCfg:
    return GraphormerCfg(
        past_candles=60,
        wall_nodes_per_side=5,
        specialist_nodes=8,
        candle_feat_dim=48,
        wall_feat_dim=8,
        portfolio_feat_dim=7,
        d_model=32,
        n_heads=4,
        n_layers=2,
        max_spatial_dist=16,
        skip_strides=[5, 15],
        num_modes=6,
        max_contracts=5,
        max_limit_offset_ticks=4,
        num_brackets=4,
        dropout=0.0,
    )


def _random_graph_batch(batch_size: int, seed: int = 0) -> GraphBatch:
    gen = torch.Generator().manual_seed(seed)
    return GraphBatch(
        candle_feats=torch.randn((batch_size, 61, 48), generator=gen),
        bid_walls=torch.randn((batch_size, 5, 8), generator=gen),
        ask_walls=torch.randn((batch_size, 5, 8), generator=gen),
        specialist_slots=torch.randn((batch_size, 7, 128), generator=gen),
        portfolio_vec=torch.randn((batch_size, 7), generator=gen),
    )


def test_futures_env_passive_nonfill_adverse_fill_and_1555_flatten() -> None:
    settings = load_settings()
    # Normal XNYS trading day: 2026-03-10 (Tuesday)
    base_et = datetime(2026, 3, 10, 15, 52, tzinfo=ET)
    bars = [
        SimBar(
            ts_utc=(base_et + timedelta(minutes=0)).astimezone(UTC),
            open=5800.0,
            high=5801.0,
            low=5799.75,
            close=5800.0,
            volume=100.0,
            bid_price=5800.0,
            ask_price=5800.25,
            bid_wall_depth=100.0,
            ask_wall_depth=100.0,
        ),
        # Bar 1: passive long rests at 5799.50 (2 ticks below 5800 bid); low is 5799.75 -> NO FILL!
        SimBar(
            ts_utc=(base_et + timedelta(minutes=1)).astimezone(UTC),
            open=5800.0,
            high=5801.0,
            low=5799.75,
            close=5800.50,
            volume=100.0,
            bid_price=5800.0,
            ask_price=5800.25,
            bid_wall_depth=100.0,
            ask_wall_depth=100.0,
        ),
        # Bar 2: sweeps strictly through 5799.50 down to 5798.75 -> toxic fill w/ adverse selection!
        SimBar(
            ts_utc=(base_et + timedelta(minutes=2)).astimezone(UTC),
            open=5800.25,
            high=5800.50,
            low=5798.75,
            close=5799.25,
            volume=200.0,
            bid_price=5799.0,
            ask_price=5799.25,
            bid_wall_depth=100.0,
            ask_wall_depth=100.0,
        ),
        # Bar 3: 15:55 ET -> HARD FLATTEN!
        SimBar(
            ts_utc=(base_et + timedelta(minutes=3)).astimezone(UTC),
            open=5799.25,
            high=5799.75,
            low=5799.00,
            close=5799.50,
            volume=150.0,
            bid_price=5799.50,
            ask_price=5799.75,
            bid_wall_depth=100.0,
            ask_wall_depth=100.0,
        ),
    ]

    env = QueueReactiveFuturesEnv.from_rl_config(bars, settings.rl_train, symbol="MES")
    fb0 = env.reset()
    assert fb0.raw_contracts == 0
    assert fb0.to_vector().shape == (7,)

    # Step 1: submit PASSIVE_LONG 2 ticks below bid (5799.50) -> arrives on Bar 1, does NOT fill
    passive_ticket = OrderTicket(
        decision_ts_utc=bars[0].ts_utc,
        symbol="MES",
        mode=OrderMode.PASSIVE_LONG,
        contracts=2,
        limit_offset_ticks=2,
        bracket_idx=0,
        stop_ticks=8,
        target_ticks=12,
    )
    res1 = env.step(passive_ticket)
    assert res1.fill_event is None
    assert res1.fees_paid_usd == 0.0  # Unfilled passive order pays ZERO fee!
    assert res1.feedback.raw_contracts == 0
    assert res1.feedback.working_order_flag == 1.0

    # Step 2: HOLD while resting order is swept through on Bar 2 -> adverse-selected fill
    hold_ticket = OrderTicket(
        decision_ts_utc=bars[1].ts_utc,
        symbol="MES",
        mode=OrderMode.HOLD,
        contracts=0,
        limit_offset_ticks=0,
        bracket_idx=0,
        stop_ticks=8,
        target_ticks=12,
    )
    res2 = env.step(hold_ticket)
    assert res2.fill_event == "passive_long_swept_adverse"
    assert res2.feedback.raw_contracts == 2
    assert res2.adverse_selection_cost_usd > 0.0
    assert pytest.approx(res2.fees_paid_usd, abs=1e-6) == 2 * 0.35

    # Step 3: Bar 3 is 15:55 ET -> forced flatten even when ticket is HOLD
    res3 = env.step(hold_ticket)
    assert res3.forced_flat is True
    assert res3.done is True
    assert res3.fill_event == "forced_flat_1555"
    assert res3.feedback.raw_contracts == 0
    assert res3.feedback.time_to_1555_flat_norm == 0.0


def test_futures_env_es_spec_and_conservative_stop_first_intrabar_bracket() -> None:
    settings = load_settings()
    base_et = datetime(2026, 3, 10, 10, 30, tzinfo=ET)
    bars = [
        SimBar(
            ts_utc=(base_et + timedelta(minutes=0)).astimezone(UTC),
            open=5800.0,
            high=5800.5,
            low=5799.5,
            close=5800.0,
            volume=500.0,
            bid_price=5800.0,
            ask_price=5800.25,
        ),
        # Bar 1: marketable long fills at ask + 0.25 tick slip = 5800.3125
        SimBar(
            ts_utc=(base_et + timedelta(minutes=1)).astimezone(UTC),
            open=5800.0,
            high=5800.5,
            low=5799.75,
            close=5800.25,
            volume=500.0,
            bid_price=5800.0,
            ask_price=5800.25,
        ),
        # Bar 2: wide volatile bar breaches BOTH stop (-4 ticks = -1.0pt) AND target (+6 ticks)
        SimBar(
            ts_utc=(base_et + timedelta(minutes=2)).astimezone(UTC),
            open=5800.25,
            high=5805.0,
            low=5795.0,
            close=5804.0,
            volume=1000.0,
            bid_price=5803.75,
            ask_price=5804.0,
        ),
    ]
    env = QueueReactiveFuturesEnv.from_rl_config(bars, settings.rl_train, symbol="ES")
    env.reset()

    buy_ticket = OrderTicket(
        decision_ts_utc=bars[0].ts_utc,
        symbol="ES",
        mode=OrderMode.MARKETABLE_LONG,
        contracts=1,
        limit_offset_ticks=0,
        bracket_idx=0,
        stop_ticks=4,
        target_ticks=6,
    )
    res1 = env.step(buy_ticket)
    assert res1.fill_event == "marketable_long_filled"
    assert pytest.approx(res1.fees_paid_usd, abs=1e-6) == 1.40
    assert res1.feedback.raw_contracts == 1

    hold_ticket = OrderTicket(
        decision_ts_utc=bars[1].ts_utc,
        symbol="ES",
        mode=OrderMode.HOLD,
        contracts=0,
        limit_offset_ticks=0,
        bracket_idx=0,
        stop_ticks=4,
        target_ticks=6,
    )
    res2 = env.step(hold_ticket)
    # Conservative stop-first resolution MUST pick stop over target when both breach in same bar
    assert res2.fill_event == "bracket_stop_long"
    assert res2.feedback.raw_contracts == 0
    assert res2.realized_pnl_usd < 0.0


def test_evt_gpd_heavy_tail_and_fallback() -> None:
    rng = np.random.default_rng(101)
    # Heavy-tailed Student-t(df=3) returns (scaled) to exercise Peaks-Over-Threshold GPD fit
    heavy_returns = rng.standard_t(df=3, size=2000) * 0.01
    est = estimate_evt_gpd_cvar(
        heavy_returns,
        alpha=0.05,
        threshold_quantile=0.10,
        min_exceedances=16,
    )
    assert est.used_gpd is True
    assert est.n_exceedances >= 16
    assert est.cvar_alpha < est.var_alpha < 0.0
    assert est.xi > 0.0  # heavy tail detected

    # Small sample fallback when exceedances < min_exceedances
    small = rng.normal(loc=0.0, scale=0.01, size=25)
    est_fb = estimate_evt_gpd_cvar(small, alpha=0.05, threshold_quantile=0.10, min_exceedances=16)
    assert est_fb.used_gpd is False
    assert est_fb.cvar_alpha <= est_fb.var_alpha


def test_stage1_iql_warmstart_and_stage2_iqn_cvar_ppo_reduce_loss() -> None:
    torch.manual_seed(77)
    cfg = _small_graphormer_cfg()
    model = GrandOrderGenGraphormer(cfg=cfg)
    settings = load_settings()

    # Check expectile & quantile Huber loss primitives
    e_pos = expectile_loss(torch.tensor([2.0]), tau=0.70)
    e_neg = expectile_loss(torch.tensor([-2.0]), tau=0.70)
    assert float(e_pos.item()) > float(e_neg.item())

    qh = quantile_huber_loss(
        pred_quantiles=torch.zeros(4, 8),
        target_quantiles=torch.ones(4, 8),
        taus=torch.linspace(0.1, 0.9, 8).unsqueeze(0).expand(4, -1),
    )
    assert float(qh.item()) > 0.0

    # Stage 1 Offline IQL warm-start reduces BC + critic loss on synthetic batch
    bsz = 16
    obs = _random_graph_batch(bsz, seed=10)
    next_obs = _random_graph_batch(bsz, seed=11)
    offline_batch = OfflineTransitionBatch(
        obs=obs,
        next_obs=next_obs,
        mode_actions=torch.full((bsz,), int(OrderMode.PASSIVE_LONG), dtype=torch.long),
        contracts_actions=torch.zeros(bsz, dtype=torch.long),
        offset_actions=torch.ones(bsz, dtype=torch.long),
        bracket_actions=torch.zeros(bsz, dtype=torch.long),
        rewards=torch.full((bsz,), 5.0, dtype=torch.float32),
        dones=torch.zeros(bsz, dtype=torch.float32),
    )
    iql = IqlWarmstartTrainer(model, cfg=settings.rl_train.iql)
    m_first = iql.train_step(offline_batch)
    for _ in range(12):
        m_last = iql.train_step(offline_batch)
    assert m_last["bc_loss"] < m_first["bc_loss"]

    # Stage 2 IQN-CVaR-PPO rollout update reduces loss cleanly
    t_len = 24
    r_obs = _random_graph_batch(t_len, seed=20)
    mode_a = torch.randint(0, 6, (t_len,))
    contracts_a = torch.randint(0, 5, (t_len,))
    offset_a = torch.randint(0, 5, (t_len,))
    bracket_a = torch.randint(0, 4, (t_len,))

    with torch.no_grad():
        old_lp, _, pred_q, _, _ = model.evaluate_actions(
            r_obs, mode_a, contracts_a, offset_a, bracket_a, num_quantiles=32
        )
        old_vals = pred_q.mean(dim=-1)

    rewards = torch.linspace(-20.0, 10.0, t_len)
    dones = torch.zeros(t_len)
    dones[-1] = 1.0
    rollout = RolloutBatch(
        obs=r_obs,
        mode_actions=mode_a,
        contracts_actions=contracts_a,
        offset_actions=offset_a,
        bracket_actions=bracket_a,
        old_log_probs=old_lp.detach(),
        rewards=rewards,
        dones=dones,
        old_values=old_vals.detach(),
    )

    ppo = IqnCvarPpoTrainer(model, cfg=settings.rl_train.iqn_cvar_ppo)
    stats_0 = ppo.update(rollout)
    for _ in range(4):
        stats_last = ppo.update(rollout)
    assert np.isfinite(stats_0["total_loss"])
    assert np.isfinite(stats_last["total_loss"])
    assert stats_last["iqn_loss"] < stats_0["iqn_loss"]
    assert stats_last["evt_cvar_95"] < 0.0
