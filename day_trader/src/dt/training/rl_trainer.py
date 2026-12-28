"""Phase 5: Dual-GPU 79-Node GrandOrderGenGraphormer Training (Stage 1 IQL -> Stage 2 IQN-CVaR-PPO).

Trains purely on **Out-of-Fold (OOF)** specialist slots (``slot_status == 1``) on the
``$1,000`` ``SPY`` contract specification (``unit_shares=0.30``, max 5 tranches = ``1.50`` shares,
mandatory ``15:55 ET`` / ``12:55 ET`` early-close flatten).

Uses session-parallel batched GPU rollouts across XNYS sessions for high GPU Tensor Core
utilization, running two independent risk/seed configurations in parallel across ``cuda:0``
(seed 42) and ``cuda:1`` (seed 137) on the pre-validation OOF fold (``<= 2026-03-31``) and
selecting the winning checkpoint strictly on the purged pre-holdout OOF validation fold
(``2026-04-01..2026-09-30``) before the ``2026-10-01..2026-12-24`` OOS holdout is ever touched.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributions import Categorical

from dt.common.calendar import IntradaySessionCalendar
from dt.common.config import (
    ContractSpecCfg,
    DtSettings,
    Exp030BackfillCfg,
    Exp032BackfillCfg,
    IqnCvarPpoCfg,
    SimCfg,
    load_settings,
)
from dt.common.paths import dt_path
from dt.common.schemas import OrderMode, OrderTicket, PortfolioFeedbackState
from dt.execution.cbf_qp import CbfQpSafetyShield
from dt.execution.scod_gate import ScodFeedGate
from dt.models.graphormer.graph_builder import GraphBatch
from dt.models.graphormer.model import GrandOrderGenGraphormer
from dt.rl.iql_warmstart import IqlWarmstartTrainer, OfflineTransitionBatch
from dt.rl.iqn_cvar_ppo import IqnCvarPpoTrainer, RolloutBatch
from dt.sim.futures_env import QueueReactiveFuturesEnv, SimBar
from dt.training.dataset import IntradayDatasetCache

_RL_REWARD_SCALE: float = 20.0


@dataclass(frozen=True)
class GraphormerRlHyperparams:
    """Training hyperparameters for Stage 1 IQL warm-start and Stage 2 IQN-CVaR-PPO."""

    iql_sessions: int = 260
    iql_epochs: int = 8
    iql_batch_size: int = 256
    ppo_iterations: int = 24
    ppo_sessions_per_iter: int = 24
    ppo_minibatch_size: int = 256
    val_eval_every: int = 4
    symbol: str = "SPY"


@dataclass(frozen=True)
class SessionEpisodeSlice:
    """Contiguous index slice for one XNYS trading day inside ``IntradayDatasetCache``."""

    session_id: int
    indices: np.ndarray  # global bar indices [s_lo .. s_hi)


def group_sessions_from_indices(
    cache: IntradayDatasetCache,
    bar_indices: np.ndarray,
    *,
    min_bars: int = 16,
) -> list[SessionEpisodeSlice]:
    """Group sorted bar indices into contiguous per-session intraday episodes."""
    if len(bar_indices) == 0:
        return []
    idx = np.sort(np.asarray(bar_indices, dtype=np.int64))
    sids = cache.session_ids[idx]
    breaks = np.flatnonzero(np.diff(sids) != 0) + 1
    bounds = np.concatenate([[0], breaks, [len(idx)]])
    episodes: list[SessionEpisodeSlice] = []
    for k in range(len(bounds) - 1):
        sub = idx[bounds[k] : bounds[k + 1]]
        if len(sub) >= min_bars:
            episodes.append(SessionEpisodeSlice(session_id=int(sids[bounds[k]]), indices=sub))
    return episodes


def build_sim_bars_for_session(
    cache: IntradayDatasetCache,
    indices: np.ndarray,
    *,
    tick_size: float = 0.01,
    cost_multiplier: float = 1.0,
) -> list[SimBar]:
    """Construct ``SimBar`` sequence for one session, optionally scaling spread width."""
    ohlcv = cache.spy_ohlcv[indices]
    t0s = cache.t0_epoch_s[indices]
    bw = cache.bid_walls[indices, 0, 1]
    aw = cache.ask_walls[indices, 0, 1]
    rv15 = cache.master_feats[indices, 12]

    bars: list[SimBar] = []
    for i in range(len(indices)):
        ts = datetime.fromtimestamp(float(t0s[i]), tz=UTC)
        o, h, low, c, vol, bp, ap = [float(x) for x in ohlcv[i]]
        mid = 0.5 * (bp + ap)
        half_spr = 0.5 * max(tick_size, (ap - bp)) * float(cost_multiplier)
        bp_eff = max(tick_size, mid - half_spr)
        ap_eff = mid + half_spr
        b_depth = float(np.expm1(min(float(bw[i]), 16.0)))
        a_depth = float(np.expm1(min(float(aw[i]), 16.0)))
        rv_ticks = max(1.0, float(rv15[i]) * c / max(tick_size, 1e-6))
        bars.append(
            SimBar(
                ts_utc=ts,
                open=o,
                high=h,
                low=low,
                close=c,
                volume=vol,
                bid_price=bp_eff,
                ask_price=ap_eff,
                bid_wall_depth=max(10.0, b_depth),
                ask_wall_depth=max(10.0, a_depth),
                realized_vol_ticks=rv_ticks,
            )
        )
    return bars


def build_graph_batch_from_cache(
    cache: IntradayDatasetCache,
    packed_slots_all: np.ndarray,
    indices: np.ndarray,
    portfolio_vecs: np.ndarray,
    *,
    past_candles: int = 60,
    candle_feat_dim: int = 48,
    device: torch.device | str = "cpu",
) -> GraphBatch:
    """Vectorized ``GraphBatch`` assembly for bar ``indices`` + live ``portfolio_vecs``."""
    idx = np.asarray(indices, dtype=np.int64)
    candles = cache.slice_window_batch(
        cache.master_feats, idx, past_candles + 1, candle_feat_dim
    )
    bid_w = cache.bid_walls[idx].astype(np.float32, copy=False)
    ask_w = cache.ask_walls[idx].astype(np.float32, copy=False)
    sp_slots = packed_slots_all[idx].astype(np.float32, copy=False)
    p_vecs = np.asarray(portfolio_vecs, dtype=np.float32)

    return GraphBatch(
        candle_feats=torch.as_tensor(candles, dtype=torch.float32, device=device),
        bid_walls=torch.as_tensor(bid_w, dtype=torch.float32, device=device),
        ask_walls=torch.as_tensor(ask_w, dtype=torch.float32, device=device),
        specialist_slots=torch.as_tensor(sp_slots, dtype=torch.float32, device=device),
        portfolio_vec=torch.as_tensor(p_vecs, dtype=torch.float32, device=device),
    )


def _vectorized_scod_allow_mask(
    scod_gate: ScodFeedGate,
    master_feats: np.ndarray,
    indices: np.ndarray,
) -> dict[int, bool]:
    """Batch-evaluate SCOD Mahalanobis gate across all bar indices in one BLAS operation."""
    feats = np.asarray(master_feats[indices], dtype=np.float64)
    finite_ok = np.all(np.isfinite(feats), axis=1)
    if scod_gate.is_fitted and scod_gate._mean is not None and scod_gate._precision is not None:
        diff = np.where(finite_ok[:, None], feats - scod_gate._mean[None, :], 0.0)
        quad = np.sum((diff @ scod_gate._precision) * diff, axis=1)
        mdist = np.sqrt(np.maximum(quad, 0.0))
        allow = finite_ok & (mdist <= scod_gate.cfg.scod_mahalanobis_max)
    else:
        allow = finite_ok
    return {int(g): bool(ok) for g, ok in zip(indices, allow, strict=True)}


def compute_signed_gross_15m_edge_usd(
    mode_idx: int,
    contracts_idx: int,
    fwd_ret_15: float,
    mid_px: float,
    spec: ContractSpecCfg,
    *,
    clip_usd: float = 10.0,
) -> float:
    """Unbiased signed gross 15m directional USD payoff (no friction subtraction, no max(0,.)).

    ``CbfQpSafetyShield`` compares ``ticket.expected_edge_usd`` against
    ``round_trip_friction + band_margin``. Therefore, ``expected_edge_head`` must predict
    expected **gross** directional USD move on active trade actions (``mode_idx >= 2``)
    without subtracting friction a second time and without positive rectification bias.
    """
    qty = float(contracts_idx + 1)
    gross_move = float(fwd_ret_15) * float(mid_px) * float(spec.point_value_usd) * qty
    if mode_idx in (int(OrderMode.PASSIVE_LONG), int(OrderMode.MARKETABLE_LONG)):
        signed_gross = gross_move
    elif mode_idx in (int(OrderMode.PASSIVE_SHORT), int(OrderMode.MARKETABLE_SHORT)):
        signed_gross = -gross_move
    else:
        return 0.0
    return float(np.clip(signed_gross, -clip_usd, clip_usd))


def compute_masked_expected_edge_loss(
    pred_edge_usd: torch.Tensor,
    target_edge_usd: torch.Tensor,
    mode_actions: torch.Tensor,
) -> torch.Tensor | None:
    """MSE loss on ``expected_edge_head`` strictly over active directional entries (mode >= 2).

    Excludes ``HOLD`` (0) and ``FLATTEN`` (1) rows from the MSE denominator so 90%-HOLD
    bars never shrink ``E[target | X]`` toward zero.
    """
    active_mask = mode_actions >= int(OrderMode.PASSIVE_LONG)
    if not bool(active_mask.any()):
        return None
    return F.mse_loss(pred_edge_usd[active_mask], target_edge_usd[active_mask])


def _behavioral_ticket_from_oof(
    decision_ts: datetime,
    symbol: str,
    sp_slot_7x128: np.ndarray,
    feedback: PortfolioFeedbackState,
    mid_price: float,
    unit_shares: float,
    bracket_grid: Sequence[tuple[int, int]],
    rng: np.random.Generator,
) -> tuple[OrderTicket, int, int, int, int]:
    """Selective OOF-specialist behavioral policy respecting open brackets & churn friction."""
    # Weight specialists by OOF predictive strength (DeltaLag, FredFormer, Sundial, 429k-PIT CGCMA)
    s_mbo = float(sp_slot_7x128[0, 3])
    s_tlob = float(sp_slot_7x128[1, 4])
    s_delta = float(sp_slot_7x128[2, 0]) * 0.85
    s_fred = float(sp_slot_7x128[3, 15]) * 900.0
    s_sun = float(sp_slot_7x128[4, 9]) * 0.05
    s_cgcma = float(np.sum(sp_slot_7x128[5, :15])) * 0.30
    s_macro = float(sp_slot_7x128[6, 2] - sp_slot_7x128[6, 0]) * 0.08

    raw_sig = (
        0.33 * s_delta
        + 0.27 * s_fred
        + 0.12 * s_sun
        + 0.10 * s_cgcma
        + 0.08 * s_tlob
        + 0.05 * s_mbo
        + 0.05 * s_macro
    )
    consensus = float(np.tanh(raw_sig))
    abs_c = abs(consensus)
    cur_pos = feedback.raw_contracts

    if feedback.time_to_1555_flat_norm <= 0.04:
        mode = OrderMode.FLATTEN if cur_pos != 0 else OrderMode.HOLD
        c_idx, o_idx, b_idx = 0, 0, 2
    elif cur_pos != 0:
        # Already in a bracketed position: HOLD unless strong opposite signal or exploration flatten
        same_side = (cur_pos > 0 and consensus > -0.15) or (cur_pos < 0 and consensus < 0.15)
        if same_side and rng.random() < 0.94:
            mode = OrderMode.HOLD
            c_idx, o_idx, b_idx = max(0, abs(cur_pos) - 1), 0, 2
        else:
            mode = OrderMode.FLATTEN
            c_idx, o_idx, b_idx = 0, 0, 2
    elif rng.random() < 0.08:
        # Controlled exploration of entries when flat
        mode = OrderMode(int(rng.choice([2, 3, 4, 5])))
        c_idx = int(rng.integers(1, 5))
        is_mkt = mode in (OrderMode.MARKETABLE_LONG, OrderMode.MARKETABLE_SHORT)
        o_idx = 0 if is_mkt else int(rng.integers(0, 2))
        b_idx = int(rng.integers(2, len(bracket_grid)))
    elif abs_c < 0.18:
        # Patient HOLD inside low-conviction chop
        mode = OrderMode.HOLD
        c_idx, o_idx, b_idx = 0, 0, 2
    else:
        c_idx = min(4, max(1, int(round(abs_c * 5.0)) - 1))
        b_idx = 3 if abs_c > 0.36 else 2
        if consensus > 0:
            mode = OrderMode.MARKETABLE_LONG if abs_c > 0.38 else OrderMode.PASSIVE_LONG
        else:
            mode = OrderMode.MARKETABLE_SHORT if abs_c > 0.38 else OrderMode.PASSIVE_SHORT
        is_mkt = mode in (OrderMode.MARKETABLE_LONG, OrderMode.MARKETABLE_SHORT)
        o_idx = 0 if is_mkt else 1

    contracts = 0 if mode in (OrderMode.HOLD, OrderMode.FLATTEN) else (c_idx + 1)
    stop_t, tgt_t = bracket_grid[b_idx]
    est_gross_ret = max(1.5e-4, abs_c * 0.0025) if contracts > 0 else 0.0
    est_edge_usd = float(contracts * unit_shares * mid_price * est_gross_ret)
    ticket = OrderTicket(
        decision_ts_utc=decision_ts,
        symbol=symbol,
        mode=mode,
        contracts=contracts,
        limit_offset_ticks=o_idx,
        bracket_idx=b_idx,
        stop_ticks=int(stop_t),
        target_ticks=int(tgt_t),
        expected_edge_usd=est_edge_usd,
        cvar_95_usd=-0.20,
        reason="iql_behavioral_oof",
    )
    return ticket, int(mode), c_idx, o_idx, b_idx


def _collect_offline_iql_dataset(
    cache: IntradayDatasetCache,
    packed_slots_all: np.ndarray,
    episodes: Sequence[SessionEpisodeSlice],
    settings: DtSettings,
    *,
    symbol: str = "SPY",
    max_sessions: int = 260,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate realistic multi-session offline transition buffer inside QueueReactiveFuturesEnv."""
    rng = np.random.default_rng(seed)
    spec = settings.rl_train.contracts[symbol]
    sim_cfg = settings.rl_train.sim
    cal = IntradaySessionCalendar(
        exchange=settings.data.calendar.exchange,
        flat_by_et=settings.risk_exec.cbf_qp.flat_by_et,
        early_flat_by_et=settings.risk_exec.cbf_qp.early_flat_by_et,
        moc_cutoff_et=settings.data.calendar.moc_cutoff_et,
    )
    brackets = settings.models.sundial_flow.bracket_grid_ticks

    if len(episodes) > max_sessions:
        sel_idx = np.unique(
            np.concatenate(
                [
                    np.linspace(0, len(episodes) - 1, max_sessions // 2, dtype=np.int64),
                    rng.choice(len(episodes), size=max_sessions // 2, replace=False),
                ]
            )
        )
        chosen_eps = [episodes[int(i)] for i in sel_idx]
    else:
        chosen_eps = list(episodes)

    obs_idx_l: list[int] = []
    next_idx_l: list[int] = []
    fb_l: list[np.ndarray] = []
    next_fb_l: list[np.ndarray] = []
    modes_l: list[int] = []
    cnts_l: list[int] = []
    offs_l: list[int] = []
    brks_l: list[int] = []
    rews_l: list[float] = []
    dones_l: list[float] = []
    edge_targets_l: list[float] = []

    for ep in chosen_eps:
        sim_bars = build_sim_bars_for_session(cache, ep.indices, tick_size=spec.tick_size)
        if len(sim_bars) < 4:
            continue
        env = QueueReactiveFuturesEnv(
            bars=sim_bars,
            symbol=symbol,
            contract_spec=spec,
            sim_cfg=sim_cfg,
            max_contracts=settings.models.graphormer.max_contracts,
            calendar=cal,
        )
        fb = env.reset()
        for step_k in range(len(sim_bars) - 1):
            g_cur = int(ep.indices[step_k])
            g_nxt = int(ep.indices[step_k + 1])
            mid_px = 0.5 * (sim_bars[step_k].bid_price + sim_bars[step_k].ask_price)
            ticket, m_a, c_a, o_a, b_a = _behavioral_ticket_from_oof(
                sim_bars[step_k].ts_utc,
                symbol,
                packed_slots_all[g_cur],
                fb,
                mid_px,
                spec.unit_shares,
                brackets,
                rng,
            )
            res = env.step(ticket)

            # Unbiased signed gross 15m USD payoff (no friction double-count, no max(0,.) bias!)
            fwd_ret_15 = float(cache.tbl_realized_ret[g_cur])
            realized_edge = compute_signed_gross_15m_edge_usd(
                m_a, c_a, fwd_ret_15, mid_px, spec
            )

            obs_idx_l.append(g_cur)
            next_idx_l.append(g_nxt)
            fb_l.append(fb.to_vector())
            next_fb_l.append(res.feedback.to_vector())
            modes_l.append(m_a)
            cnts_l.append(c_a)
            offs_l.append(o_a)
            brks_l.append(b_a)
            rews_l.append(float(res.reward_usd) * _RL_REWARD_SCALE)
            dones_l.append(1.0 if res.done else 0.0)
            edge_targets_l.append(realized_edge)

            fb = res.feedback
            if res.done:
                break

    return {
        "obs_idx": np.asarray(obs_idx_l, dtype=np.int64),
        "next_idx": np.asarray(next_idx_l, dtype=np.int64),
        "fb": np.asarray(fb_l, dtype=np.float32),
        "next_fb": np.asarray(next_fb_l, dtype=np.float32),
        "modes": np.asarray(modes_l, dtype=np.int64),
        "contracts": np.asarray(cnts_l, dtype=np.int64),
        "offsets": np.asarray(offs_l, dtype=np.int64),
        "brackets": np.asarray(brks_l, dtype=np.int64),
        "rewards": np.asarray(rews_l, dtype=np.float32),
        "dones": np.asarray(dones_l, dtype=np.float32),
        "edge_targets": np.asarray(edge_targets_l, dtype=np.float32),
    }


@torch.no_grad()
def evaluate_policy_on_episodes(
    policy: GrandOrderGenGraphormer,
    cache: IntradayDatasetCache,
    packed_slots_all: np.ndarray,
    episodes: Sequence[SessionEpisodeSlice],
    settings: DtSettings,
    scod_gate: ScodFeedGate,
    *,
    device: torch.device,
    symbol: str = "SPY",
    cost_multiplier: float = 1.0,
    session_batch_size: int = 128,
) -> dict[str, Any]:
    """Session-parallel batched GPU simulation of Graphormer + ScodFeedGate + CbfQpSafetyShield."""
    policy.eval()
    base_spec = settings.rl_train.contracts[symbol]
    base_sim = settings.rl_train.sim
    sim_cfg = SimCfg(
        default_symbol=base_sim.default_symbol,
        initial_cash_usd=base_sim.initial_cash_usd,
        wire_latency_bars=base_sim.wire_latency_bars,
        queue_ahead_fraction=base_sim.queue_ahead_fraction,
        adverse_selection_ticks=base_sim.adverse_selection_ticks * float(cost_multiplier),
        marketable_slippage_ticks=base_sim.marketable_slippage_ticks * float(cost_multiplier),
    )
    cal = IntradaySessionCalendar(
        exchange=settings.data.calendar.exchange,
        flat_by_et=settings.risk_exec.cbf_qp.flat_by_et,
        early_flat_by_et=settings.risk_exec.cbf_qp.early_flat_by_et,
        moc_cutoff_et=settings.data.calendar.moc_cutoff_et,
    )
    cbf = CbfQpSafetyShield(
        cfg=settings.risk_exec.cbf_qp,
        contract_spec=base_spec,
        calendar=cal,
    )

    valid_eps = [ep for ep in episodes if len(ep.indices) >= 2]
    if not valid_eps:
        return {
            "n_sessions": 0,
            "net_pnl_usd": 0.0,
            "net_return_pct": 0.0,
            "final_equity_usd": base_sim.initial_cash_usd,
            "annualized_sharpe": 0.0,
            "annualized_sortino": 0.0,
            "max_drawdown_usd": 0.0,
            "max_drawdown_pct": 0.0,
            "worst_day_pnl_usd": 0.0,
            "daily_win_rate_active": 0.0,
            "daily_win_rate_all": 0.0,
            "active_trading_days": 0,
            "trade_fill_events": 0,
            "total_fees_usd": 0.0,
            "total_adverse_selection_usd": 0.0,
            "flatten_compliance_pct": 100.0,
            "cbf_modifications": 0,
            "scod_blocks": 0,
            "daily_returns": [],
            "bar_returns": [],
        }

    all_bar_idx = np.concatenate([ep.indices for ep in valid_eps])
    scod_ok_map = _vectorized_scod_allow_mask(scod_gate, cache.master_feats, all_bar_idx)

    num_q = settings.rl_train.iqn_cvar_ppo.num_quantiles
    cvar_a = settings.rl_train.iqn_cvar_ppo.cvar_alpha
    k_tail = max(1, int(math.ceil(cvar_a * num_q)))
    brackets = policy.bracket_grid_ticks

    daily_pnls: list[float] = []
    per_session_step_rewards: list[list[float]] = []
    total_fees = 0.0
    total_adv_cost = 0.0
    trade_fills = 0
    flat_sessions = 0
    cbf_modifications = 0
    scod_blocks = 0

    for chunk_st in range(0, len(valid_eps), session_batch_size):
        chunk_eps = valid_eps[chunk_st : chunk_st + session_batch_size]
        s_cnt = len(chunk_eps)
        bars_list = [
            build_sim_bars_for_session(
                cache, ep.indices, tick_size=base_spec.tick_size, cost_multiplier=cost_multiplier
            )
            for ep in chunk_eps
        ]
        envs = [
            QueueReactiveFuturesEnv(
                bars=bars_list[i],
                symbol=symbol,
                contract_spec=base_spec,
                sim_cfg=sim_cfg,
                max_contracts=settings.models.graphormer.max_contracts,
                calendar=cal,
            )
            for i in range(s_cnt)
        ]
        fbs = [env.reset() for env in envs]
        active = [True] * s_cnt
        day_pnl_chunk = [0.0] * s_cnt
        rew_traces: list[list[float]] = [[] for _ in range(s_cnt)]
        max_steps = max(len(b) - 1 for b in bars_list)

        for step_k in range(max_steps):
            act_slots = [
                i for i in range(s_cnt) if active[i] and step_k < (len(bars_list[i]) - 1)
            ]
            if not act_slots:
                break

            g_arr = np.asarray(
                [int(chunk_eps[i].indices[step_k]) for i in act_slots], dtype=np.int64
            )
            fb_arr = np.stack([fbs[i].to_vector() for i in act_slots], axis=0)
            gb = build_graph_batch_from_cache(
                cache,
                packed_slots_all,
                g_arr,
                fb_arr,
                past_candles=policy.cfg.past_candles,
                candle_feat_dim=policy.cfg.candle_feat_dim,
                device=device,
            )
            out = policy.forward(gb, num_quantiles=num_q)
            m_np = out.mode_logits.argmax(dim=-1).detach().cpu().numpy()
            c_np = out.contracts_logits.argmax(dim=-1).detach().cpu().numpy()
            o_np = out.offset_logits.argmax(dim=-1).detach().cpu().numpy()
            b_np = out.bracket_logits.argmax(dim=-1).detach().cpu().numpy()
            e_np = out.expected_edge_usd.detach().cpu().numpy()
            cv_np = (
                torch.topk(out.quantile_values, k=k_tail, dim=-1, largest=False)
                .values.mean(dim=-1)
                .detach()
                .cpu()
                .numpy()
            )

            for j, slot_i in enumerate(act_slots):
                g_idx = int(g_arr[j])
                bar_now = bars_list[slot_i][step_k]
                mode = OrderMode(int(m_np[j]))
                c_idx = int(c_np[j])
                o_idx = int(o_np[j])
                b_idx = int(b_np[j])
                stp_t, tgt_t = brackets[b_idx]
                contracts = 0 if mode in (OrderMode.HOLD, OrderMode.FLATTEN) else (c_idx + 1)

                raw_ticket = OrderTicket(
                    decision_ts_utc=bar_now.ts_utc,
                    symbol=symbol,
                    mode=mode,
                    contracts=contracts,
                    limit_offset_ticks=o_idx,
                    bracket_idx=b_idx,
                    stop_ticks=stp_t,
                    target_ticks=tgt_t,
                    expected_edge_usd=float(e_np[j]),
                    cvar_95_usd=float(cv_np[j]),
                    reason="graphormer_policy",
                )

                if (not scod_ok_map.get(g_idx, True)) and mode not in (
                    OrderMode.HOLD,
                    OrderMode.FLATTEN,
                ):
                    scod_blocks += 1
                    gated_ticket = OrderTicket(
                        decision_ts_utc=bar_now.ts_utc,
                        symbol=symbol,
                        mode=OrderMode.HOLD,
                        contracts=0,
                        limit_offset_ticks=0,
                        bracket_idx=b_idx,
                        stop_ticks=stp_t,
                        target_ticks=tgt_t,
                        expected_edge_usd=float(e_np[j]),
                        cvar_95_usd=float(cv_np[j]),
                        reason="scod_blocked",
                    )
                else:
                    gated_ticket = raw_ticket

                mid_px = 0.5 * (bar_now.bid_price + bar_now.ask_price)
                if mid_px <= 0.0:
                    mid_px = bar_now.close
                spr_ticks = max(
                    1.0, (bar_now.ask_price - bar_now.bid_price) / base_spec.tick_size
                )
                cbf_res = cbf.project(
                    ticket=gated_ticket,
                    current_contracts=envs[slot_i].position,
                    daily_pnl_usd=day_pnl_chunk[slot_i],
                    spread_ticks=spr_ticks,
                    reference_price=mid_px,
                )
                if cbf_res.was_modified:
                    cbf_modifications += 1

                step_res = envs[slot_i].step(cbf_res.ticket)
                day_pnl_chunk[slot_i] += step_res.reward_usd
                rew_traces[slot_i].append(float(step_res.reward_usd))

                total_fees += step_res.fees_paid_usd
                total_adv_cost += step_res.adverse_selection_cost_usd
                if step_res.fill_event is not None and step_res.fill_event != "flatten_noop":
                    trade_fills += 1

                fbs[slot_i] = step_res.feedback
                if step_res.done:
                    active[slot_i] = False

        for i in range(s_cnt):
            if envs[i].position == 0:
                flat_sessions += 1
            daily_pnls.append(float(day_pnl_chunk[i]))
            per_session_step_rewards.append(rew_traces[i])

    # Replay step rewards in exact chronological order for cumulative equity, MDD & bar returns
    cum_equity = base_sim.initial_cash_usd
    peak_equity = cum_equity
    max_dd_usd = 0.0
    bar_returns: list[float] = []
    for trace in per_session_step_rewards:
        for r_usd in trace:
            bar_returns.append(float(r_usd / max(cum_equity, 100.0)))
            cum_equity += r_usd
            peak_equity = max(peak_equity, cum_equity)
            max_dd_usd = max(max_dd_usd, peak_equity - cum_equity)

    n_sess = max(1, len(daily_pnls))
    daily_arr = np.asarray(daily_pnls, dtype=np.float64)
    daily_rets = daily_arr / base_sim.initial_cash_usd
    bar_arr = np.asarray(bar_returns, dtype=np.float64)

    if len(daily_rets) >= 2 and float(np.std(daily_rets, ddof=1)) > 1e-12:
        ann_sharpe = float(np.mean(daily_rets) / np.std(daily_rets, ddof=1) * math.sqrt(252.0))
        downside = daily_rets[daily_rets < 0.0]
        down_std = math.sqrt(float(np.mean(downside * downside))) if len(downside) > 0 else 1e-9
        ann_sortino = float(np.mean(daily_rets) / max(down_std, 1e-9) * math.sqrt(252.0))
    else:
        ann_sharpe = 0.0
        ann_sortino = 0.0

    active_days = daily_arr[np.abs(daily_arr) > 1e-9]
    win_rate_active = float(np.mean(active_days > 0.0)) if len(active_days) > 0 else 0.0
    win_rate_all = float(np.mean(daily_arr > 0.0)) if len(daily_arr) > 0 else 0.0
    net_pnl_usd = float(np.sum(daily_arr))

    return {
        "n_sessions": int(len(daily_pnls)),
        "net_pnl_usd": round(net_pnl_usd, 4),
        "net_return_pct": round(100.0 * net_pnl_usd / base_sim.initial_cash_usd, 4),
        "final_equity_usd": round(base_sim.initial_cash_usd + net_pnl_usd, 4),
        "annualized_sharpe": round(ann_sharpe, 4),
        "annualized_sortino": round(ann_sortino, 4),
        "max_drawdown_usd": round(max_dd_usd, 4),
        "max_drawdown_pct": round(100.0 * max_dd_usd / base_sim.initial_cash_usd, 4),
        "worst_day_pnl_usd": round(float(np.min(daily_arr)) if len(daily_arr) > 0 else 0.0, 4),
        "daily_win_rate_active": round(win_rate_active, 4),
        "daily_win_rate_all": round(win_rate_all, 4),
        "active_trading_days": int(len(active_days)),
        "trade_fill_events": int(trade_fills),
        "total_fees_usd": round(total_fees, 4),
        "total_adverse_selection_usd": round(total_adv_cost, 4),
        "flatten_compliance_pct": round(100.0 * flat_sessions / float(n_sess), 2),
        "cbf_modifications": int(cbf_modifications),
        "scod_blocks": int(scod_blocks),
        "daily_returns": daily_rets.tolist(),
        "bar_returns": bar_arr.tolist(),
    }


@torch.no_grad()
def _collect_parallel_ppo_rollout(
    policy: GrandOrderGenGraphormer,
    cache: IntradayDatasetCache,
    packed_slots_all: np.ndarray,
    selected_eps: Sequence[SessionEpisodeSlice],
    settings: DtSettings,
    *,
    device: torch.device,
    symbol: str,
    num_quantiles: int,
    cvar_alpha: float,
) -> tuple[RolloutBatch | None, torch.Tensor | None]:
    """Roll out multiple intraday sessions simultaneously on GPU and concatenate per-episode."""
    policy.eval()
    spec: ContractSpecCfg = settings.rl_train.contracts[symbol]
    cal = IntradaySessionCalendar(
        exchange=settings.data.calendar.exchange,
        flat_by_et=settings.risk_exec.cbf_qp.flat_by_et,
        early_flat_by_et=settings.risk_exec.cbf_qp.early_flat_by_et,
        moc_cutoff_et=settings.data.calendar.moc_cutoff_et,
    )
    cbf = CbfQpSafetyShield(cfg=settings.risk_exec.cbf_qp, contract_spec=spec, calendar=cal)

    valid_eps = [ep for ep in selected_eps if len(ep.indices) >= 4]
    if not valid_eps:
        return None, None

    s_cnt = len(valid_eps)
    bars_list = [
        build_sim_bars_for_session(cache, ep.indices, tick_size=spec.tick_size) for ep in valid_eps
    ]
    envs = [
        QueueReactiveFuturesEnv(
            bars=bars_list[i],
            symbol=symbol,
            contract_spec=spec,
            sim_cfg=settings.rl_train.sim,
            max_contracts=policy.cfg.max_contracts,
            calendar=cal,
        )
        for i in range(s_cnt)
    ]
    fbs = [env.reset() for env in envs]
    active = [True] * s_cnt
    day_pnls = [0.0] * s_cnt
    max_steps = max(len(b) - 1 for b in bars_list)
    k_tail = max(1, int(math.ceil(cvar_alpha * num_quantiles)))
    brackets = policy.bracket_grid_ticks

    # Store per-episode transition lists so concatenation preserves exact episode boundaries for GAE
    ep_records: list[list[tuple[Any, ...]]] = [[] for _ in range(s_cnt)]

    for step_k in range(max_steps):
        act_slots = [i for i in range(s_cnt) if active[i] and step_k < (len(bars_list[i]) - 1)]
        if not act_slots:
            break

        g_arr = np.asarray([int(valid_eps[i].indices[step_k]) for i in act_slots], dtype=np.int64)
        fb_arr = np.stack([fbs[i].to_vector() for i in act_slots], axis=0)
        gb = build_graph_batch_from_cache(
            cache,
            packed_slots_all,
            g_arr,
            fb_arr,
            past_candles=policy.cfg.past_candles,
            candle_feat_dim=policy.cfg.candle_feat_dim,
            device=device,
        )
        out = policy.forward(gb, num_quantiles=num_quantiles)
        d_m = Categorical(logits=out.mode_logits)
        d_c = Categorical(logits=out.contracts_logits)
        d_o = Categorical(logits=out.offset_logits)
        d_b = Categorical(logits=out.bracket_logits)

        m_t = d_m.sample()
        c_t = d_c.sample()
        o_t = d_o.sample()
        b_t = d_b.sample()
        lp_t = d_m.log_prob(m_t) + d_c.log_prob(c_t) + d_o.log_prob(o_t) + d_b.log_prob(b_t)
        val_t = out.quantile_values.mean(dim=-1)
        cv_t = torch.topk(out.quantile_values, k=k_tail, dim=-1, largest=False).values.mean(dim=-1)

        m_np = m_t.detach().cpu().numpy()
        c_np = c_t.detach().cpu().numpy()
        o_np = o_t.detach().cpu().numpy()
        b_np = b_t.detach().cpu().numpy()
        lp_np = lp_t.detach().cpu().numpy()
        val_np = val_t.detach().cpu().numpy()
        e_np = out.expected_edge_usd.detach().cpu().numpy()
        cv_np = cv_t.detach().cpu().numpy()

        for j, slot_i in enumerate(act_slots):
            g_idx = int(g_arr[j])
            bar_now = bars_list[slot_i][step_k]
            m_idx = int(m_np[j])
            c_idx = int(c_np[j])
            o_idx = int(o_np[j])
            b_idx = int(b_np[j])
            mode = OrderMode(m_idx)
            stp_t, tgt_t = brackets[b_idx]
            contracts = 0 if mode in (OrderMode.HOLD, OrderMode.FLATTEN) else (c_idx + 1)

            raw_ticket = OrderTicket(
                decision_ts_utc=bar_now.ts_utc,
                symbol=symbol,
                mode=mode,
                contracts=contracts,
                limit_offset_ticks=o_idx,
                bracket_idx=b_idx,
                stop_ticks=stp_t,
                target_ticks=tgt_t,
                expected_edge_usd=float(e_np[j]),
                cvar_95_usd=float(cv_np[j]),
                reason="graphormer_policy",
            )
            mid_px = 0.5 * (bar_now.bid_price + bar_now.ask_price)
            if mid_px <= 0.0:
                mid_px = bar_now.close
            spr_ticks = max(1.0, (bar_now.ask_price - bar_now.bid_price) / spec.tick_size)
            cbf_res = cbf.project(
                ticket=raw_ticket,
                current_contracts=envs[slot_i].position,
                daily_pnl_usd=day_pnls[slot_i],
                spread_ticks=spr_ticks,
                reference_price=mid_px,
            )
            step_res = envs[slot_i].step(cbf_res.ticket)
            day_pnls[slot_i] += step_res.reward_usd

            fwd_r = float(cache.tbl_realized_ret[g_idx])
            e_y = compute_signed_gross_15m_edge_usd(m_idx, c_idx, fwd_r, mid_px, spec)

            ep_records[slot_i].append(
                (
                    g_idx,
                    fb_arr[j],
                    m_idx,
                    c_idx,
                    o_idx,
                    b_idx,
                    float(lp_np[j]),
                    float(val_np[j]),
                    float(step_res.reward_usd) * _RL_REWARD_SCALE,
                    1.0 if step_res.done else 0.0,
                    e_y,
                )
            )
            fbs[slot_i] = step_res.feedback
            if step_res.done:
                active[slot_i] = False

    flat_recs = [rec for ep_l in ep_records for rec in ep_l]
    if len(flat_recs) < 8:
        return None, None

    r_idx = np.asarray([r[0] for r in flat_recs], dtype=np.int64)
    r_fb = np.stack([r[1] for r in flat_recs], axis=0)
    roll_obs = build_graph_batch_from_cache(
        cache,
        packed_slots_all,
        r_idx,
        r_fb,
        past_candles=policy.cfg.past_candles,
        candle_feat_dim=policy.cfg.candle_feat_dim,
        device=device,
    )
    rollout = RolloutBatch(
        obs=roll_obs,
        mode_actions=torch.as_tensor([r[2] for r in flat_recs], dtype=torch.long, device=device),
        contracts_actions=torch.as_tensor(
            [r[3] for r in flat_recs], dtype=torch.long, device=device
        ),
        offset_actions=torch.as_tensor([r[4] for r in flat_recs], dtype=torch.long, device=device),
        bracket_actions=torch.as_tensor(
            [r[5] for r in flat_recs], dtype=torch.long, device=device
        ),
        old_log_probs=torch.as_tensor(
            [r[6] for r in flat_recs], dtype=torch.float32, device=device
        ),
        old_values=torch.as_tensor([r[7] for r in flat_recs], dtype=torch.float32, device=device),
        rewards=torch.as_tensor([r[8] for r in flat_recs], dtype=torch.float32, device=device),
        dones=torch.as_tensor([r[9] for r in flat_recs], dtype=torch.float32, device=device),
    )
    edge_y = torch.as_tensor([r[10] for r in flat_recs], dtype=torch.float32, device=device)
    return rollout, edge_y


def _rl_worker_process(
    device_str: str,
    seed: int,
    lambda_cvar: float,
    ppo_lr: float,
    cache_dir_str: str,
    specialists_dir_str: str,
    worker_out_dir_str: str,
    train_idx_path: str,
    val_idx_path: str,
    hparams_dict: dict[str, Any],
) -> None:
    """Single GPU worker running Stage 1 IQL -> Stage 2 IQN-CVaR-PPO + purged val selection."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    settings = load_settings()
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True

    cache = IntradayDatasetCache(Path(cache_dir_str), preload_ram=True)
    sp_dir = Path(specialists_dir_str)
    packed_slots = np.load(sp_dir / "packed_slots_all.npy", mmap_mode="r")
    slot_status = np.load(sp_dir / "slot_status.npy")

    train_idx = np.load(Path(train_idx_path))
    val_idx = np.load(Path(val_idx_path))

    # Hard mechanical OOF guard: NEVER train Graphormer on in-sample or OOS specialist scores!
    if not np.all(slot_status[train_idx] == 1):
        raise ValueError("PIT/OOF violation: RL train_idx contains non-OOF specialist rows!")
    if not np.all(slot_status[val_idx] == 1):
        raise ValueError("PIT/OOF violation: RL val_idx contains non-OOF specialist rows!")

    w_out = Path(worker_out_dir_str)
    w_out.mkdir(parents=True, exist_ok=True)
    hp = GraphormerRlHyperparams(**hparams_dict)

    scod_gate = ScodFeedGate(settings.risk_exec.freshness)
    scod_npz = sp_dir.parent / "scod_gate.npz"
    if scod_npz.exists():
        z = np.load(scod_npz)
        scod_gate._mean = np.asarray(z["mean"], dtype=np.float64)
        scod_gate._precision = np.asarray(z["precision"], dtype=np.float64)
        scod_gate._is_fitted = True

    model = GrandOrderGenGraphormer(
        cfg=settings.models.graphormer,
        bracket_grid_ticks=settings.models.sundial_flow.bracket_grid_ticks,
    ).to(device)

    train_eps = group_sessions_from_indices(cache, train_idx)
    val_eps = group_sessions_from_indices(cache, val_idx)
    t0 = time.monotonic()

    # ---------------------------------------------------------------- Stage 1: Offline IQL
    iql_buf = _collect_offline_iql_dataset(
        cache,
        packed_slots,
        train_eps,
        settings,
        symbol=hp.symbol,
        max_sessions=hp.iql_sessions,
        seed=seed,
    )
    iql_trainer = IqlWarmstartTrainer(model, settings.rl_train.iql)
    edge_opt = torch.optim.AdamW(model.expected_edge_head.parameters(), lr=settings.rl_train.iql.lr)
    rng = np.random.default_rng(seed)
    n_trans = len(iql_buf["obs_idx"])

    last_iql_metrics: dict[str, float] = {}
    for ep_i in range(hp.iql_epochs):
        perm = rng.permutation(n_trans)
        for st in range(0, n_trans, hp.iql_batch_size):
            b = perm[st : st + hp.iql_batch_size]
            if len(b) < 4:
                continue
            obs_gb = build_graph_batch_from_cache(
                cache,
                packed_slots,
                iql_buf["obs_idx"][b],
                iql_buf["fb"][b],
                past_candles=model.cfg.past_candles,
                candle_feat_dim=model.cfg.candle_feat_dim,
                device=device,
            )
            nxt_gb = build_graph_batch_from_cache(
                cache,
                packed_slots,
                iql_buf["next_idx"][b],
                iql_buf["next_fb"][b],
                past_candles=model.cfg.past_candles,
                candle_feat_dim=model.cfg.candle_feat_dim,
                device=device,
            )
            batch_iql = OfflineTransitionBatch(
                obs=obs_gb,
                next_obs=nxt_gb,
                mode_actions=torch.as_tensor(iql_buf["modes"][b], dtype=torch.long, device=device),
                contracts_actions=torch.as_tensor(
                    iql_buf["contracts"][b], dtype=torch.long, device=device
                ),
                offset_actions=torch.as_tensor(
                    iql_buf["offsets"][b], dtype=torch.long, device=device
                ),
                bracket_actions=torch.as_tensor(
                    iql_buf["brackets"][b], dtype=torch.long, device=device
                ),
                rewards=torch.as_tensor(iql_buf["rewards"][b], dtype=torch.float32, device=device),
                dones=torch.as_tensor(iql_buf["dones"][b], dtype=torch.float32, device=device),
            )
            last_iql_metrics = iql_trainer.train_step(batch_iql)

            # Train expected_edge_head STRICTLY on directional entry actions (HOLD/FLATTEN masked!)
            y_edge = torch.as_tensor(
                iql_buf["edge_targets"][b], dtype=torch.float32, device=device
            )
            out_e = model.forward(obs_gb)
            edge_loss = compute_masked_expected_edge_loss(
                out_e.expected_edge_usd, y_edge, batch_iql.mode_actions
            )
            if edge_loss is not None:
                edge_opt.zero_grad(set_to_none=True)
                edge_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.expected_edge_head.parameters(), max_norm=1.0)
                edge_opt.step()

        print(
            f"[{device_str}|seed={seed}] Stage1 IQL epoch {ep_i + 1}/{hp.iql_epochs} "
            f"v_loss={last_iql_metrics.get('v_loss', 0.0):.4f} "
            f"bc_loss={last_iql_metrics.get('bc_loss', 0.0):.4f}",
            flush=True,
        )

    torch.save(model.state_dict(), w_out / "graphormer_iql_stage1.pt")
    val_iql = evaluate_policy_on_episodes(
        model,
        cache,
        packed_slots,
        val_eps,
        settings,
        scod_gate,
        device=device,
        symbol=hp.symbol,
    )

    def _selection_objective(v_res: dict[str, Any]) -> float:
        sr = float(v_res["annualized_sharpe"])
        mdd_pen = 1.5 * (float(v_res["max_drawdown_usd"]) / 30.0)
        inactivity_pen = 0.75 if int(v_res["trade_fill_events"]) < 5 else 0.0
        return sr - mdd_pen - inactivity_pen

    best_score = _selection_objective(val_iql)
    best_val_metrics = val_iql
    best_state = copy.deepcopy(model.state_dict())
    best_tag = "iql_stage1"

    print(
        f"[{device_str}|seed={seed}] Post-IQL val: PnL=${val_iql['net_pnl_usd']:+.2f} "
        f"Sharpe={val_iql['annualized_sharpe']:+.3f} MDD=${val_iql['max_drawdown_usd']:.2f} "
        f"fills={val_iql['trade_fill_events']} score={best_score:+.3f}",
        flush=True,
    )

    # ---------------------------------------------------------------- Stage 2: IQN-CVaR-PPO
    base_ppo = settings.rl_train.iqn_cvar_ppo
    ppo_cfg = IqnCvarPpoCfg(
        num_quantiles=base_ppo.num_quantiles,
        cvar_alpha=base_ppo.cvar_alpha,
        lambda_cvar=lambda_cvar,
        evt_threshold_quantile=base_ppo.evt_threshold_quantile,
        evt_min_exceedances=base_ppo.evt_min_exceedances,
        clip_eps=base_ppo.clip_eps,
        gae_lambda=base_ppo.gae_lambda,
        discount_gamma=base_ppo.discount_gamma,
        entropy_coef=base_ppo.entropy_coef,
        value_coef=base_ppo.value_coef,
        lr=ppo_lr,
        ppo_epochs=base_ppo.ppo_epochs,
        max_grad_norm=base_ppo.max_grad_norm,
    )
    ppo_trainer = IqnCvarPpoTrainer(model, ppo_cfg)

    last_ppo_metrics: dict[str, float] = {}
    for it in range(1, hp.ppo_iterations + 1):
        ep_choices = rng.choice(
            len(train_eps),
            size=min(hp.ppo_sessions_per_iter, len(train_eps)),
            replace=False,
        )
        chosen_eps = [train_eps[int(i)] for i in ep_choices]
        rollout, edge_targets_t = _collect_parallel_ppo_rollout(
            model,
            cache,
            packed_slots,
            chosen_eps,
            settings,
            device=device,
            symbol=hp.symbol,
            num_quantiles=ppo_cfg.num_quantiles,
            cvar_alpha=ppo_cfg.cvar_alpha,
        )
        if rollout is None or edge_targets_t is None:
            continue

        last_ppo_metrics = ppo_trainer.update(rollout, minibatch_size=hp.ppo_minibatch_size)

        # Auxiliary masked MSE calibration so PPO trunk updates never drift expected_edge_head
        model.train()
        n_roll = rollout.obs.batch_size
        for _aux_ep in range(2):
            for st in range(0, n_roll, hp.ppo_minibatch_size):
                sl_i = torch.arange(st, min(n_roll, st + hp.ppo_minibatch_size), device=device)
                mb_modes = rollout.mode_actions[sl_i]
                if not bool((mb_modes >= int(OrderMode.PASSIVE_LONG)).any()):
                    continue
                with torch.no_grad():
                    out_mb = model.forward(rollout.obs.slice_indices(sl_i))
                    emb_detached = out_mb.active_embedding.detach()
                pred_edge_mb = model.expected_edge_head(emb_detached).squeeze(-1)
                el = compute_masked_expected_edge_loss(
                    pred_edge_mb, edge_targets_t[sl_i], mb_modes
                )
                if el is not None:
                    edge_opt.zero_grad(set_to_none=True)
                    el.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.expected_edge_head.parameters(), max_norm=1.0
                    )
                    edge_opt.step()

        if it % hp.val_eval_every == 0 or it == hp.ppo_iterations:
            val_m = evaluate_policy_on_episodes(
                model,
                cache,
                packed_slots,
                val_eps,
                settings,
                scod_gate,
                device=device,
                symbol=hp.symbol,
            )
            sc_now = _selection_objective(val_m)
            if sc_now > best_score:
                best_score = sc_now
                best_val_metrics = val_m
                best_state = copy.deepcopy(model.state_dict())
                best_tag = f"iqn_cvar_ppo_iter{it}"
            print(
                f"[{device_str}|seed={seed}] PPO iter {it}/{hp.ppo_iterations} "
                f"loss={last_ppo_metrics.get('total_loss', 0.0):.4f} "
                f"val_PnL=${val_m['net_pnl_usd']:+.2f} "
                f"val_Sharpe={val_m['annualized_sharpe']:+.3f} "
                f"fills={val_m['trade_fill_events']} best_score={best_score:+.3f}",
                flush=True,
            )

    torch.save(best_state, w_out / "graphormer_best.pt")
    np.save(w_out / "val_daily_returns.npy", np.asarray(best_val_metrics["daily_returns"]))
    np.save(w_out / "val_iql_daily_returns.npy", np.asarray(val_iql["daily_returns"]))

    clean_val = {
        k: v for k, v in best_val_metrics.items() if k not in ("daily_returns", "bar_returns")
    }
    summary = {
        "device": device_str,
        "seed": seed,
        "lambda_cvar": lambda_cvar,
        "ppo_lr": ppo_lr,
        "selected_checkpoint_tag": best_tag,
        "selection_score": round(best_score, 4),
        "last_iql_metrics": last_iql_metrics,
        "last_ppo_metrics": last_ppo_metrics,
        "best_val_metrics": clean_val,
        "wall_time_s": round(time.monotonic() - t0, 2),
    }
    (w_out / "worker_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


def train_graphormer_dual_gpu(
    cache: IntradayDatasetCache,
    bundle_dir: Path | None = None,
    *,
    settings: DtSettings | None = None,
    experiment: Literal["exp030", "exp032"] = "exp032",
    hparams: GraphormerRlHyperparams | None = None,
    use_multiprocessing: bool = True,
) -> dict[str, Any]:
    """Run parallel dual-GPU Stage 1 IQL -> Stage 2 IQN-CVaR-PPO and select on purged val fold."""
    cfg = settings or load_settings()
    hp = hparams or GraphormerRlHyperparams()
    bcfg: Exp030BackfillCfg | Exp032BackfillCfg = (
        cfg.data.exp032_backfill if experiment == "exp032" else cfg.data.exp030_backfill
    )
    default_bdir = (
        dt_path(bcfg.model_bundle_dir)
        if isinstance(bcfg, Exp032BackfillCfg)
        else dt_path("models/exp030")
    )
    bdir = Path(bundle_dir) if bundle_dir is not None else default_bdir
    sp_dir = bdir / "specialists"
    bdir.mkdir(parents=True, exist_ok=True)

    slot_status = np.load(sp_dir / "slot_status.npy")
    splits = cache.chronological_splits(
        dev_end_date=bcfg.dev_end_date,
        val_start_date=bcfg.val_start_date,
        oos_start_date=bcfg.oos_start_date,
        purge_minutes=cfg.models.oof.purge_minutes,
        embargo_minutes=cfg.models.oof.embargo_minutes,
    )

    oof_train_idx = np.flatnonzero(splits.rl_train_mask & (slot_status == 1)).astype(np.int64)
    oof_val_idx = np.flatnonzero(splits.rl_val_mask & (slot_status == 1)).astype(np.int64)

    if len(oof_train_idx) < 32 or len(oof_val_idx) < 16:
        all_oof = np.flatnonzero(splits.dev_mask & (slot_status == 1)).astype(np.int64)
        cut = max(16, int(0.75 * len(all_oof)))
        oof_train_idx = all_oof[:cut]
        oof_val_idx = all_oof[cut:]

    scod_gate = ScodFeedGate(cfg.risk_exec.freshness)
    scod_sample = (
        oof_train_idx
        if len(oof_train_idx) <= 50000
        else oof_train_idx[np.linspace(0, len(oof_train_idx) - 1, 50000, dtype=np.int64)]
    )
    scod_gate.fit(cache.master_feats[scod_sample])
    assert scod_gate._mean is not None and scod_gate._precision is not None
    np.savez(bdir / "scod_gate.npz", mean=scod_gate._mean, precision=scod_gate._precision)

    rl_tmp = bdir / "_rl_workers"
    rl_tmp.mkdir(parents=True, exist_ok=True)
    tr_p = rl_tmp / "oof_train_idx.npy"
    va_p = rl_tmp / "oof_val_idx.npy"
    np.save(tr_p, oof_train_idx)
    np.save(va_p, oof_val_idx)

    hp_dict = {
        "iql_sessions": hp.iql_sessions,
        "iql_epochs": hp.iql_epochs,
        "iql_batch_size": hp.iql_batch_size,
        "ppo_iterations": hp.ppo_iterations,
        "ppo_sessions_per_iter": hp.ppo_sessions_per_iter,
        "ppo_minibatch_size": hp.ppo_minibatch_size,
        "val_eval_every": hp.val_eval_every,
        "symbol": hp.symbol,
    }

    w0_dir = rl_tmp / "gpu0_seed42"
    w1_dir = rl_tmp / "gpu1_seed137"
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    t0_wall = time.monotonic()

    if use_multiprocessing and n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p0 = ctx.Process(
            target=_rl_worker_process,
            args=(
                "cuda:0",
                42,
                cfg.rl_train.iqn_cvar_ppo.lambda_cvar,
                cfg.rl_train.iqn_cvar_ppo.lr,
                str(cache.cache_dir),
                str(sp_dir),
                str(w0_dir),
                str(tr_p),
                str(va_p),
                hp_dict,
            ),
        )
        p1 = ctx.Process(
            target=_rl_worker_process,
            args=(
                "cuda:1",
                137,
                cfg.rl_train.iqn_cvar_ppo.lambda_cvar * 1.35,
                cfg.rl_train.iqn_cvar_ppo.lr * 0.80,
                str(cache.cache_dir),
                str(sp_dir),
                str(w1_dir),
                str(tr_p),
                str(va_p),
                hp_dict,
            ),
        )
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(
                f"Dual-GPU Graphormer RL worker failed: exitcodes=({p0.exitcode}, {p1.exitcode})"
            )
    else:
        dev0 = "cuda:0" if n_gpus >= 1 else "cpu"
        dev1 = "cuda:1" if n_gpus >= 2 else dev0
        _rl_worker_process(
            dev0,
            42,
            cfg.rl_train.iqn_cvar_ppo.lambda_cvar,
            cfg.rl_train.iqn_cvar_ppo.lr,
            str(cache.cache_dir),
            str(sp_dir),
            str(w0_dir),
            str(tr_p),
            str(va_p),
            hp_dict,
        )
        _rl_worker_process(
            dev1,
            137,
            cfg.rl_train.iqn_cvar_ppo.lambda_cvar * 1.35,
            cfg.rl_train.iqn_cvar_ppo.lr * 0.80,
            str(cache.cache_dir),
            str(sp_dir),
            str(w1_dir),
            str(tr_p),
            str(va_p),
            hp_dict,
        )

    s0 = json.loads((w0_dir / "worker_summary.json").read_text(encoding="utf-8"))
    s1 = json.loads((w1_dir / "worker_summary.json").read_text(encoding="utf-8"))

    winner_dir = w0_dir if float(s0["selection_score"]) >= float(s1["selection_score"]) else w1_dir
    winner_summary = s0 if winner_dir == w0_dir else s1

    best_ckpt_bytes = (winner_dir / "graphormer_best.pt").read_bytes()
    (bdir / "graphormer.pt").write_bytes(best_ckpt_bytes)

    rl_summary = {
        "n_gpus_detected": n_gpus,
        "dual_gpu_parallel": bool(use_multiprocessing and n_gpus >= 2),
        "oof_train_bars": int(len(oof_train_idx)),
        "oof_val_bars": int(len(oof_val_idx)),
        "worker_gpu0_seed42": s0,
        "worker_gpu1_seed137": s1,
        "selected_winner_seed": int(winner_summary["seed"]),
        "selected_winner_score": float(winner_summary["selection_score"]),
        "wall_time_s": round(time.monotonic() - t0_wall, 2),
    }
    (bdir / "rl_training_summary.json").write_text(
        json.dumps(rl_summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return rl_summary
