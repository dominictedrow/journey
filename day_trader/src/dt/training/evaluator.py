"""Phase 6: Strict Out-of-Sample Evaluator (1x & 2x costs, Panel CPCV(6,2) PBO, DSR, RAS)."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from dt.common.calendar import IntradaySessionCalendar
from dt.common.config import (
    EXECUTION_MODE_LOCKED,
    DtSettings,
    Exp030BackfillCfg,
    Exp032BackfillCfg,
    load_settings,
)
from dt.common.paths import dt_path
from dt.common.schemas import OrderMode, OrderTicket
from dt.models.graphormer.model import GrandOrderGenGraphormer
from dt.orchestrator.cycle import DayTraderEnsemble
from dt.sim.futures_env import QueueReactiveFuturesEnv
from dt.training.dataset import IntradayDatasetCache
from dt.training.rl_trainer import (
    SessionEpisodeSlice,
    build_sim_bars_for_session,
    evaluate_policy_on_episodes,
    group_sessions_from_indices,
)
from dt.validation.dsr_ras import autocorrelated_dsr, rademacher_anti_serum
from dt.validation.panel_cpcv import PanelCpcv, compute_pbo


def _evaluate_intraday_buy_hold_baseline(
    cache: IntradayDatasetCache,
    episodes: Sequence[SessionEpisodeSlice],
    settings: DtSettings,
    *,
    symbol: str = "SPY",
    contracts: int = 5,
    cost_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Simulate intraday 09:31 ET buy -> 15:55 ET / 12:55 ET flat baseline on ``SPY``."""
    spec = settings.rl_train.contracts[symbol]
    sim_cfg = settings.rl_train.sim
    cal = IntradaySessionCalendar(
        exchange=settings.data.calendar.exchange,
        flat_by_et=settings.risk_exec.cbf_qp.flat_by_et,
        early_flat_by_et=settings.risk_exec.cbf_qp.early_flat_by_et,
        moc_cutoff_et=settings.data.calendar.moc_cutoff_et,
    )

    daily_pnls: list[float] = []
    bar_returns: list[float] = []
    cum_eq = sim_cfg.initial_cash_usd
    peak_eq = cum_eq
    max_dd = 0.0

    for ep in episodes:
        sim_bars = build_sim_bars_for_session(
            cache, ep.indices, tick_size=spec.tick_size, cost_multiplier=cost_multiplier
        )
        if len(sim_bars) < 2:
            continue
        env = QueueReactiveFuturesEnv(
            bars=sim_bars,
            symbol=symbol,
            contract_spec=spec,
            sim_cfg=sim_cfg,
            max_contracts=settings.models.graphormer.max_contracts,
            calendar=cal,
        )
        env.reset()
        day_pnl = 0.0
        for step_k in range(len(sim_bars) - 1):
            ts = sim_bars[step_k].ts_utc
            if step_k == 0:
                tkt = OrderTicket(
                    decision_ts_utc=ts,
                    symbol=symbol,
                    mode=OrderMode.MARKETABLE_LONG,
                    contracts=contracts,
                    limit_offset_ticks=0,
                    bracket_idx=3,
                    stop_ticks=5000,
                    target_ticks=5000,
                    expected_edge_usd=1.0,
                    reason="intraday_buy_hold_open",
                )
            else:
                tkt = OrderTicket(
                    decision_ts_utc=ts,
                    symbol=symbol,
                    mode=OrderMode.HOLD,
                    contracts=0,
                    limit_offset_ticks=0,
                    bracket_idx=3,
                    stop_ticks=5000,
                    target_ticks=5000,
                    expected_edge_usd=0.0,
                    reason="intraday_buy_hold_hold",
                )
            res = env.step(tkt)
            day_pnl += res.reward_usd
            bar_returns.append(float(res.reward_usd / max(cum_eq, 100.0)))
            cum_eq += res.reward_usd
            peak_eq = max(peak_eq, cum_eq)
            max_dd = max(max_dd, peak_eq - cum_eq)
            if res.done:
                break
        daily_pnls.append(float(day_pnl))

    d_arr = np.asarray(daily_pnls, dtype=np.float64)
    d_ret = d_arr / sim_cfg.initial_cash_usd
    sr = (
        float(np.mean(d_ret) / np.std(d_ret, ddof=1) * math.sqrt(252.0))
        if len(d_ret) >= 2 and float(np.std(d_ret, ddof=1)) > 1e-12
        else 0.0
    )
    net_pnl = float(np.sum(d_arr))
    return {
        "net_pnl_usd": round(net_pnl, 4),
        "net_return_pct": round(100.0 * net_pnl / sim_cfg.initial_cash_usd, 4),
        "annualized_sharpe": round(sr, 4),
        "max_drawdown_usd": round(max_dd, 4),
        "daily_returns": d_ret.tolist(),
        "bar_returns": bar_returns,
    }


def _sharpe_1d(r: np.ndarray, periods_per_year: float) -> float:
    arr = np.asarray(r, dtype=np.float64)
    if arr.size < 3:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-14:
        return 0.0
    return float(np.mean(arr) / sd * math.sqrt(periods_per_year))


def evaluate_oos_and_cpcv(
    cache: IntradayDatasetCache,
    bundle_dir: Path | None = None,
    *,
    settings: DtSettings | None = None,
    experiment: Literal["exp030", "exp032"] = "exp032",
    promote_if_retained: bool = True,
    active_dir: Path | None = None,
) -> dict[str, Any]:
    """Run strict OOS holdout + Panel CPCV(6,2) + Autocorrelated DSR + RAS evaluation."""
    t0 = time.monotonic()
    cfg = settings or load_settings()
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

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ensemble = DayTraderEnsemble(
        cfg,
        device=device,
        connect_alpaca=False,
        checkpoint_dir=bdir,
    )
    if ensemble.executor.paper_lock.execution_mode != EXECUTION_MODE_LOCKED:
        raise PermissionError("Paper lock violation in evaluator")

    packed_slots = np.load(sp_dir / "packed_slots_all.npy", mmap_mode="r")
    slot_status = np.load(sp_dir / "slot_status.npy")

    splits = cache.chronological_splits(
        dev_end_date=bcfg.dev_end_date,
        val_start_date=bcfg.val_start_date,
        oos_start_date=bcfg.oos_start_date,
        purge_minutes=cfg.models.oof.purge_minutes,
        embargo_minutes=cfg.models.oof.embargo_minutes,
    )
    oos_idx = np.flatnonzero(splits.oos_mask & (slot_status == 2)).astype(np.int64)
    if len(oos_idx) == 0:
        raise ValueError("No strict OOS bars (slot_status == 2) available for evaluation")

    oos_eps = group_sessions_from_indices(cache, oos_idx, min_bars=4)
    sym = cfg.risk_exec.paper_lock.default_contract

    # 1. Primary selected frozen ensemble on OOS under 1x and 2x costs
    oos_1x = evaluate_policy_on_episodes(
        ensemble.graphormer,
        cache,
        packed_slots,
        oos_eps,
        cfg,
        ensemble.executor.scod_gate,
        device=device,
        symbol=sym,
        cost_multiplier=1.0,
    )
    oos_2x = evaluate_policy_on_episodes(
        ensemble.graphormer,
        cache,
        packed_slots,
        oos_eps,
        cfg,
        ensemble.executor.scod_gate,
        device=device,
        symbol=sym,
        cost_multiplier=2.0,
    )
    oos_3x = evaluate_policy_on_episodes(
        ensemble.graphormer,
        cache,
        packed_slots,
        oos_eps,
        cfg,
        ensemble.executor.scod_gate,
        device=device,
        symbol=sym,
        cost_multiplier=3.0,
    )
    bh_1x = _evaluate_intraday_buy_hold_baseline(
        cache, oos_eps, cfg, symbol=sym, contracts=5, cost_multiplier=1.0
    )

    # 2. Evaluate all candidate checkpoints on OOS to build (T_oos, M) matrix for CPCV/PBO/RAS
    rl_workers = bdir / "_rl_workers"
    cand_paths: list[tuple[str, Path]] = [("selected_winner", bdir / "graphormer.pt")]
    for label, rel_p in (
        ("gpu0_seed42_best", rl_workers / "gpu0_seed42" / "graphormer_best.pt"),
        ("gpu1_seed137_best", rl_workers / "gpu1_seed137" / "graphormer_best.pt"),
        ("gpu0_seed42_iql", rl_workers / "gpu0_seed42" / "graphormer_iql_stage1.pt"),
        ("gpu1_seed137_iql", rl_workers / "gpu1_seed137" / "graphormer_iql_stage1.pt"),
    ):
        if rel_p.exists():
            cand_paths.append((label, rel_p))

    trial_names: list[str] = []
    trial_bar_rets: list[np.ndarray] = []

    for c_name, c_path in cand_paths:
        if c_name == "selected_winner":
            b_r = np.asarray(oos_1x["bar_returns"], dtype=np.float64)
        else:
            cand_m = GrandOrderGenGraphormer(
                cfg=cfg.models.graphormer,
                bracket_grid_ticks=cfg.models.sundial_flow.bracket_grid_ticks,
            ).to(device)
            cand_m.load_state_dict(torch.load(c_path, map_location=device, weights_only=True))
            cand_res = evaluate_policy_on_episodes(
                cand_m,
                cache,
                packed_slots,
                oos_eps,
                cfg,
                ensemble.executor.scod_gate,
                device=device,
                symbol=sym,
                cost_multiplier=1.0,
            )
            b_r = np.asarray(cand_res["bar_returns"], dtype=np.float64)
        trial_names.append(c_name)
        trial_bar_rets.append(b_r)

    # Also include intraday buy-and-hold as reference trial column
    trial_names.append("intraday_spy_bh")
    trial_bar_rets.append(np.asarray(bh_1x["bar_returns"], dtype=np.float64))

    min_len = min(len(a) for a in trial_bar_rets)
    returns_panel = np.column_stack([a[:min_len] for a in trial_bar_rets])

    # Collect exact bar-step timestamps corresponding to returns_panel rows
    step_ts_utc: list[datetime] = []
    step_t1_utc: list[datetime] = []
    for ep in oos_eps:
        # Each episode executes at most len(ep.indices) - 1 steps
        for k in range(len(ep.indices) - 1):
            if len(step_ts_utc) >= min_len:
                break
            gi = int(ep.indices[k])
            step_ts_utc.append(datetime.fromtimestamp(float(cache.t0_epoch_s[gi]), tz=UTC))
            step_t1_utc.append(datetime.fromtimestamp(float(cache.t1_epoch_s[gi]), tz=UTC))

    # 3. Panel CPCV(6, 2) (15 purged/embargoed splits, 5 reconstructed OOS paths) + PBO
    n_unique_oos_days = len({ts.date() for ts in step_ts_utc})
    vcfg = cfg.risk_exec.validation
    eff_groups = (
        vcfg.cpcv_groups
        if n_unique_oos_days >= vcfg.cpcv_groups
        else max(3, n_unique_oos_days)
    )
    eff_k = min(vcfg.cpcv_test_groups, eff_groups - 1)
    cpcv = PanelCpcv(
        n_groups=eff_groups,
        n_test_groups=eff_k,
        purge_minutes=vcfg.purge_minutes,
        embargo_minutes=vcfg.embargo_minutes,
    )
    cpcv_splits = cpcv.split(step_ts_utc, label_end_utc=step_t1_utc)
    cpcv_paths = cpcv.reconstruct_paths(step_ts_utc, splits=cpcv_splits)

    n_trials = returns_panel.shape[1]
    is_scores = np.zeros((len(cpcv_splits), n_trials), dtype=np.float64)
    oos_scores = np.zeros((len(cpcv_splits), n_trials), dtype=np.float64)
    ann_bars = 252.0 * 384.0
    for s_i, sp in enumerate(cpcv_splits):
        for m_i in range(n_trials):
            is_scores[s_i, m_i] = _sharpe_1d(returns_panel[sp.train_indices, m_i], ann_bars)
            oos_scores[s_i, m_i] = _sharpe_1d(returns_panel[sp.test_indices, m_i], ann_bars)
            # Small deterministic tie-break jitter (1e-9 * m_i) if two trials tie identically
            is_scores[s_i, m_i] += 1e-9 * float(m_i)

    pbo_res = compute_pbo(is_scores, oos_scores)
    path_sharpes = [
        _sharpe_1d(returns_panel[p.test_indices, 0], ann_bars) for p in cpcv_paths
    ]

    # 4. Autocorrelated Deflated Sharpe Ratio (DSR) & Paleologo Rademacher Anti-Serum (RAS)
    winner_bars = returns_panel[:, 0]
    if float(np.std(winner_bars)) > 1e-15 and len(winner_bars) >= 10:
        trials_var = float(np.var([_sharpe_1d(returns_panel[:, m], 1.0) for m in range(n_trials)]))
        dsr_bars = autocorrelated_dsr(
            winner_bars,
            n_trials=n_trials,
            trials_sharpe_var=max(trials_var, 1e-12),
            confidence=vcfg.dsr_confidence,
            max_ac_lags=5,
            periods_per_year=ann_bars,
        )
        dsr_prob = float(dsr_bars.dsr)
        dsr_ann_sr = float(dsr_bars.annualized_sharpe)
        dsr_ac_inf = float(dsr_bars.autocorr_inflation)
    else:
        dsr_prob = 0.0
        dsr_ann_sr = 0.0
        dsr_ac_inf = 1.0

    ras_res = rademacher_anti_serum(
        returns_panel,
        delta=vcfg.ras_delta,
        n_draws=2000,
        seed=42,
    )

    # 5. Pre-registered RETAIN / REJECT / INCONCLUSIVE Verdict Gate
    sr_1x = float(oos_1x["annualized_sharpe"])
    sr_2x = float(oos_2x["annualized_sharpe"])
    mdd_usd = float(oos_1x["max_drawdown_usd"])
    flat_pct = float(oos_1x["flatten_compliance_pct"])
    flat_ratio = round(flat_pct / 100.0, 4)
    fills_1x = int(oos_1x["trade_fill_events"])
    pbo_val = float(pbo_res.pbo)
    max_dd_cap = min(30.0, float(cfg.risk_exec.cbf_qp.max_daily_loss_usd))

    if (
        flat_ratio < 1.0
        or mdd_usd > max_dd_cap
        or sr_1x <= 0.0
        or pbo_val >= 0.65
    ):
        verdict = "REJECT"
    elif (
        sr_1x > 0.50
        and sr_2x > 0.00
        and fills_1x > 0
        and pbo_val < 0.50
        and dsr_prob > 0.50
        and mdd_usd <= max_dd_cap
        and flat_ratio == 1.0
    ):
        verdict = "RETAIN"
    else:
        verdict = "INCONCLUSIVE"

    promoted_to_active = False
    target_active = Path(active_dir) if active_dir is not None else dt_path("models/active")
    if verdict == "RETAIN" and promote_if_retained:
        target_active.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bdir / "graphormer.pt", target_active / "graphormer.pt")
        if (bdir / "scod_gate.npz").exists():
            shutil.copy2(bdir / "scod_gate.npz", target_active / "scod_gate.npz")
        sp_dst = target_active / "specialists"
        sp_dst.mkdir(parents=True, exist_ok=True)
        for pt_f in sp_dir.glob("*_full_dev.pt"):
            shutil.copy2(pt_f, sp_dst / pt_f.name)
        promoted_to_active = True

    sp_summary_path = sp_dir / "specialist_summary.json"
    sp_summary = (
        json.loads(sp_summary_path.read_text(encoding="utf-8"))
        if sp_summary_path.exists()
        else {}
    )

    clean_1x = {k: v for k, v in oos_1x.items() if k not in ("daily_returns", "bar_returns")}
    clean_2x = {k: v for k, v in oos_2x.items() if k not in ("daily_returns", "bar_returns")}
    clean_3x = {k: v for k, v in oos_3x.items() if k not in ("daily_returns", "bar_returns")}
    clean_bh = {k: v for k, v in bh_1x.items() if k not in ("daily_returns", "bar_returns")}

    report = {
        "experiment": experiment,
        "verdict": verdict,
        "promoted_to_active": promoted_to_active,
        "execution_mode": EXECUTION_MODE_LOCKED,
        "flatten_compliance": flat_ratio,
        "oos_bars_evaluated": int(len(oos_idx)),
        "oos_sessions_evaluated": int(len(oos_eps)),
        "oos_1x_costs": clean_1x,
        "oos_2x_costs": clean_2x,
        "oos_3x_costs": clean_3x,
        "baseline_intraday_spy_bh_1x": clean_bh,
        "panel_cpcv": {
            "n_groups": eff_groups,
            "n_test_groups": eff_k,
            "n_splits": len(cpcv_splits),
            "n_reconstructed_paths": len(cpcv_paths),
            "pbo": round(pbo_val, 4),
            "mean_oos_rank": round(float(np.mean(pbo_res.oos_ranks)), 4),
            "reconstructed_path_sharpes": [round(x, 4) for x in path_sharpes],
            "mean_reconstructed_path_sharpe": round(float(np.mean(path_sharpes)), 4),
        },
        "dsr": {
            "n_trials": n_trials,
            "trial_names": trial_names,
            "dsr_probability": round(dsr_prob, 4),
            "bar_annualized_sharpe": round(dsr_ann_sr, 4),
            "autocorr_inflation": round(dsr_ac_inf, 4),
            "passes_95pct_confidence": bool(dsr_prob >= vcfg.dsr_confidence),
        },
        "ras": {
            "delta": vcfg.ras_delta,
            "empirical_rademacher": round(float(ras_res.empirical_rademacher), 6),
            "haircut_per_bar": round(float(ras_res.haircut), 6),
            "winner_raw_per_bar_sharpe": round(float(ras_res.raw_sharpes[0]), 6),
            "winner_ras_adjusted_per_bar_sharpe": round(float(ras_res.adjusted_sharpes[0]), 6),
            "winner_passes_ras": bool(ras_res.passing_mask[0]),
        },
        "specialists": sp_summary.get("specialists", {}),
        "eval_wall_time_s": round(time.monotonic() - t0, 2),
    }
    (bdir / "oos_evaluation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def evaluate_exp032_oos_and_cpcv(
    cache: IntradayDatasetCache,
    bundle_dir: Path | None = None,
    *,
    settings: DtSettings | None = None,
    promote_if_retained: bool = True,
    active_dir: Path | None = None,
) -> dict[str, Any]:
    """Run strict OOS holdout + Panel CPCV(6,2) + DSR + RAS evaluation for EXP-032."""
    return evaluate_oos_and_cpcv(
        cache,
        bundle_dir=bundle_dir,
        settings=settings,
        experiment="exp032",
        promote_if_retained=promote_if_retained,
        active_dir=active_dir,
    )


def evaluate_exp030_oos_and_cpcv(
    cache: IntradayDatasetCache,
    bundle_dir: Path | None = None,
    *,
    settings: DtSettings | None = None,
    promote_if_retained: bool = True,
    active_dir: Path | None = None,
) -> dict[str, Any]:
    """Backward-compatible wrapper evaluating an EXP-030 model bundle."""
    return evaluate_oos_and_cpcv(
        cache,
        bundle_dir=bundle_dir,
        settings=settings,
        experiment="exp030",
        promote_if_retained=promote_if_retained,
        active_dir=active_dir,
    )
