"""End-to-end training & validation pipeline smoke/orchestration driver for day_trader.

Exercises:
1. Purged Walk-Forward Out-of-Fold (OOF) split validation
2. Stage 1 Offline IQL warm-start on GrandOrderGenGraphormer
3. Stage 2 IQN-CVaR-PPO (with EVT-GPD tail risk penalty) inside QueueReactiveFuturesEnv
4. Multi-Session Panel CPCV + Autocorrelated DSR + Paleologo Rademacher Anti-Serum (RAS)

Usage:
    python scripts/train_pipeline.py --smoke
    python scripts/train_pipeline.py --real
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
import torch

from dt.common.config import load_settings
from dt.common.device import default_dtype, select_device
from dt.execution.cbf_qp import CbfQpSafetyShield
from dt.models.graphormer.graph_builder import GraphBatch, GraphBuilder
from dt.models.graphormer.model import GrandOrderGenGraphormer
from dt.rl.iql_warmstart import IqlWarmstartTrainer, OfflineTransitionBatch
from dt.rl.iqn_cvar_ppo import IqnCvarPpoTrainer, RolloutBatch
from dt.sim.futures_env import QueueReactiveFuturesEnv, SimBar
from dt.training.rl_trainer import compute_masked_expected_edge_loss
from dt.validation.dsr_ras import autocorrelated_dsr, rademacher_anti_serum
from dt.validation.panel_cpcv import PanelCpcv


def _make_random_graph_batch(
    builder: GraphBuilder,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    rng: np.random.Generator,
) -> GraphBatch:
    cfg = builder.cfg
    return GraphBatch(
        candle_feats=torch.as_tensor(
            rng.normal(0, 0.2, (batch_size, cfg.past_candles + 1, cfg.candle_feat_dim)),
            dtype=dtype,
            device=device,
        ),
        bid_walls=torch.as_tensor(
            rng.normal(0, 0.2, (batch_size, cfg.wall_nodes_per_side, cfg.wall_feat_dim)),
            dtype=dtype,
            device=device,
        ),
        ask_walls=torch.as_tensor(
            rng.normal(0, 0.2, (batch_size, cfg.wall_nodes_per_side, cfg.wall_feat_dim)),
            dtype=dtype,
            device=device,
        ),
        specialist_slots=torch.as_tensor(
            rng.normal(0, 0.2, (batch_size, 7, builder.specialist_slot_dim)),
            dtype=dtype,
            device=device,
        ),
        portfolio_vec=torch.as_tensor(
            rng.normal(0, 0.1, (batch_size, cfg.portfolio_feat_dim)),
            dtype=dtype,
            device=device,
        ),
    )


def run_training_smoke() -> dict[str, Any]:
    """Run an end-to-end IQL -> IQN-CVaR-PPO -> Panel CPCV/DSR/RAS smoke verification."""
    settings = load_settings()
    device = select_device()
    dtype = default_dtype(device)
    rng = np.random.default_rng(7)

    builder = GraphBuilder(settings.models.graphormer)
    model = GrandOrderGenGraphormer(
        cfg=settings.models.graphormer,
        bracket_grid_ticks=settings.models.sundial_flow.bracket_grid_ticks,
    ).to(device, dtype=dtype)

    # 1. Stage 1 Offline IQL Warm-Start
    bsz = 16
    states = _make_random_graph_batch(builder, bsz, device, dtype, rng)
    next_states = _make_random_graph_batch(builder, bsz, device, dtype, rng)
    iql_batch = OfflineTransitionBatch(
        obs=states,
        next_obs=next_states,
        mode_actions=torch.zeros(bsz, dtype=torch.long, device=device),
        contracts_actions=torch.zeros(bsz, dtype=torch.long, device=device),
        offset_actions=torch.zeros(bsz, dtype=torch.long, device=device),
        bracket_actions=torch.zeros(bsz, dtype=torch.long, device=device),
        rewards=torch.as_tensor(rng.normal(0.0, 1.0, bsz), dtype=dtype, device=device),
        dones=torch.zeros(bsz, dtype=dtype, device=device),
    )
    iql_trainer = IqlWarmstartTrainer(model, settings.rl_train.iql)
    iql_metrics = iql_trainer.train_step(iql_batch)

    # Verify masked expected_edge_head supervision & bps-scaled CBF-QP safety projection
    mixed_modes = torch.tensor(
        [0, 0, 1, 2, 3, 4, 5, 0, 2, 3, 0, 0, 4, 5, 0, 1],
        dtype=torch.long,
        device=device,
    )
    out_smoke = model.forward(states)
    edge_targets_smoke = torch.as_tensor(rng.normal(0.0, 0.25, bsz), dtype=dtype, device=device)
    edge_loss_t = compute_masked_expected_edge_loss(
        out_smoke.expected_edge_usd, edge_targets_smoke, mixed_modes
    )
    edge_loss_val = float(edge_loss_t.detach().cpu().item()) if edge_loss_t is not None else 0.0

    cbf_smoke = CbfQpSafetyShield(
        cfg=settings.risk_exec.cbf_qp,
        contract_spec=settings.rl_train.contracts["SPY"],
    )

    # 2. Stage 2 Queue-Reactive Rollout + IQN-CVaR-PPO Update
    start_ts = datetime(2026, 12, 23, 14, 31, tzinfo=UTC)
    sim_bars = [
        SimBar(
            ts_utc=start_ts + timedelta(minutes=i),
            open=6050.0 + 0.25 * i,
            high=6050.75 + 0.25 * i,
            low=6049.50 + 0.25 * i,
            close=6050.25 + 0.25 * i,
            volume=1200.0,
            bid_price=6050.0 + 0.25 * i,
            ask_price=6050.25 + 0.25 * i,
        )
        for i in range(18)
    ]
    env = QueueReactiveFuturesEnv(
        bars=sim_bars,
        symbol="MES",
        contract_spec=settings.rl_train.contracts["MES"],
        sim_cfg=settings.rl_train.sim,
    )
    env.reset()

    step_graphs: list[GraphBatch] = []
    modes, contracts_l, offsets, brackets = [], [], [], []
    old_lps: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    rewards, dones = [], []

    for step_idx in range(12):
        gb = _make_random_graph_batch(builder, 1, device, dtype, rng)
        ticket, stats = model.act(
            gb,
            decision_ts_utc=sim_bars[step_idx].ts_utc,
            symbol="MES",
            deterministic=False,
        )
        mid_px = 0.5 * (sim_bars[step_idx].bid_price + sim_bars[step_idx].ask_price)
        _ = cbf_smoke.project(
            ticket,
            current_contracts=env.position,
            daily_pnl_usd=0.0,
            spread_ticks=1.0,
            reference_price=mid_px / 10.0,
        )
        res = env.step(ticket)
        step_graphs.append(gb)
        modes.append(stats.mode_idx)
        contracts_l.append(stats.contracts_idx)
        offsets.append(stats.offset_idx)
        brackets.append(stats.bracket_idx)
        old_lps.append(stats.log_prob)
        values.append(stats.mean_value)
        rewards.append(res.reward_usd)
        dones.append(1.0 if res.done else 0.0)

    rew_t = torch.as_tensor(rewards, dtype=dtype, device=device)
    done_t = torch.as_tensor(dones, dtype=dtype, device=device)
    rollout = RolloutBatch(
        obs=GraphBatch.concat(step_graphs),
        mode_actions=torch.as_tensor(modes, dtype=torch.long, device=device),
        contracts_actions=torch.as_tensor(contracts_l, dtype=torch.long, device=device),
        offset_actions=torch.as_tensor(offsets, dtype=torch.long, device=device),
        bracket_actions=torch.as_tensor(brackets, dtype=torch.long, device=device),
        old_log_probs=torch.stack(old_lps).to(device=device, dtype=dtype),
        rewards=rew_t,
        dones=done_t,
        old_values=torch.stack(values).to(device=device, dtype=dtype),
    )
    ppo_trainer = IqnCvarPpoTrainer(model, settings.rl_train.iqn_cvar_ppo)
    ppo_metrics = ppo_trainer.update(rollout, minibatch_size=6)

    # 3. Panel CPCV + Autocorrelated DSR + Rademacher Anti-Serum
    session_dates = [datetime(2026, 11, 2 + d, 14, 31, tzinfo=UTC) for d in range(18)]
    ts_panel: list[datetime] = []
    for s_dt in session_dates:
        for m in range(10):
            ts_panel.append(s_dt + timedelta(minutes=m))
    cpcv = PanelCpcv.from_config(settings.risk_exec.validation)
    splits = cpcv.split(ts_panel)
    strat_returns = rng.normal(0.0002, 0.004, size=(200, 4))
    dsr_res = autocorrelated_dsr(strat_returns[:, 0], n_trials=4)
    ras_res = rademacher_anti_serum(strat_returns, delta=settings.risk_exec.validation.ras_delta)

    iql_loss = float(
        iql_metrics["v_loss"]
        if "v_loss" in iql_metrics
        else next(iter(iql_metrics.values()))
    )
    return {
        "device": str(device),
        "iql_loss": iql_loss,
        "edge_loss": edge_loss_val,
        "ppo_loss": float(ppo_metrics["total_loss"]),
        "cpcv_splits": len(splits),
        "dsr_prob": float(dsr_res.dsr),
        "ras_haircut": float(ras_res.haircut),
    }


def run_training_real(
    *,
    experiment: Literal["exp030", "exp032"] = "exp032",
    force_rebuild_cache: bool = False,
    skip_specialists: bool = False,
    skip_rl: bool = False,
    promote_if_retained: bool = True,
) -> dict[str, Any]:
    """Run full Option B real-data cache build, dual-GPU OOF specialists, RL & OOS evaluation."""
    from dt.common.paths import dt_path
    from dt.training.dataset import build_causal_intraday_cache
    from dt.training.evaluator import evaluate_oos_and_cpcv
    from dt.training.rl_trainer import train_graphormer_dual_gpu
    from dt.training.specialist_trainer import train_all_specialists_dual_gpu

    settings = load_settings()
    bundle_dir = (
        dt_path(settings.data.exp032_backfill.model_bundle_dir)
        if experiment == "exp032"
        else dt_path("models/exp030")
    )

    print(
        f"[train_pipeline --real --exp {experiment}] Phase 3: Building/loading causal cache...",
        flush=True,
    )
    cache = build_causal_intraday_cache(
        settings=settings,
        experiment=experiment,
        force_rebuild=force_rebuild_cache,
    )
    print(f"[train_pipeline --real --exp {experiment}] Cache ready: meta={cache.meta}", flush=True)

    sp_summary: dict[str, Any] = {}
    if not skip_specialists:
        print(
            f"[train_pipeline --real --exp {experiment}] Phase 4: Dual-GPU Purged Specialists...",
            flush=True,
        )
        sp_summary = train_all_specialists_dual_gpu(
            cache,
            output_dir=bundle_dir / "specialists",
            settings=settings,
            experiment=experiment,
        )

    rl_summary: dict[str, Any] = {}
    if not skip_rl:
        print(
            f"[train_pipeline --real --exp {experiment}] Phase 5: Dual-GPU 79-Node Graphormer...",
            flush=True,
        )
        rl_summary = train_graphormer_dual_gpu(
            cache,
            bundle_dir=bundle_dir,
            settings=settings,
            experiment=experiment,
        )

    print(
        f"[train_pipeline --real --exp {experiment}] Phase 6: Strict OOS Holdout + CPCV + DSR...",
        flush=True,
    )
    eval_report = evaluate_oos_and_cpcv(
        cache,
        bundle_dir=bundle_dir,
        settings=settings,
        experiment=experiment,
        promote_if_retained=promote_if_retained,
    )
    return {
        "experiment": experiment,
        "cache_meta": cache.meta,
        "specialists": sp_summary,
        "rl": rl_summary,
        "evaluation": eval_report,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train and validate the day_trader pipeline.")
    ap.add_argument("--smoke", action="store_true", help="Run synthetic end-to-end training smoke")
    ap.add_argument(
        "--real", action="store_true", help="Run full Option B dual-GPU training & OOS evaluation"
    )
    ap.add_argument(
        "--exp",
        choices=("exp030", "exp032"),
        default="exp032",
        help="Experiment configuration & model bundle target (default: exp032)",
    )
    ap.add_argument(
        "--rebuild-cache", action="store_true", help="Force rebuild of processed cache"
    )
    ap.add_argument(
        "--skip-specialists", action="store_true", help="Reuse existing OOF specialist cache"
    )
    ap.add_argument("--skip-rl", action="store_true", help="Reuse existing Graphormer checkpoint")
    args = ap.parse_args(argv)

    if args.real:
        out = run_training_real(
            experiment=args.exp,
            force_rebuild_cache=args.rebuild_cache,
            skip_specialists=args.skip_specialists,
            skip_rl=args.skip_rl,
        )
        print(json.dumps(out["evaluation"], indent=2))
        return 0

    res = run_training_smoke()
    print(
        f"[train_pipeline] device={res['device']} iql_loss={res['iql_loss']:.4f} "
        f"edge_loss={res['edge_loss']:.4f} ppo_loss={res['ppo_loss']:.4f} "
        f"cpcv_splits={res['cpcv_splits']} dsr={res['dsr_prob']:.3f} "
        f"ras_haircut={res['ras_haircut']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
