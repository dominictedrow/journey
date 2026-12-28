"""CPU-only unit & integration tests for Phase 10b Market Transformer (D-084, D-087)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from decimal import Decimal as D
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from qt.common.config import ExecutionCfg, HoldoutCfg, MarketTransformerCfg
from qt.common.config import load as load_settings
from qt.execution.pricing import PricedOrder, Reject, entry_limit, marketable_limit, price_order
from qt.models.market_transformer.data import (
    BAR_DIM,
    CTX_DIM,
    BarContextScaler,
    build_context_vector,
    build_samples_from_bars,
    extract_l2_features,
    extract_quote_features,
)
from qt.models.market_transformer.job import (
    SLOT_NAME,
    evaluate_exp009,
    limit_price_for_order,
    load_artifacts,
    passes_exp009_gate,
    save_artifacts,
    train_fold,
)
from qt.models.market_transformer.model import (
    MarketTransformer,
    market_transformer_loss,
    monotonicity_penalty,
    pinball_loss,
    predict_limit_price,
)
from qt.models.slots import STUB_VERSION, stub_name
from qt.rules.reasons import Reason
from qt.rules.types import ProposedOrder
from qt.validation.holdout import HoldoutError

DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

EXEC_CFG = ExecutionCfg.model_validate({
    "schedule_et": {
        "preopen": "09:00",
        "place": "09:45",
        "sweep": "15:30",
        "rules": "18:30",
        "fills_every_min": 5,
        "crypto_every_min": 5,
    },
    "crypto_watchdog_min": 20,
    "entry_max_open_min": 15,
    "preopen_vix": {"url": "u{symbol}", "max_age_min": 30},
    "entry_limit_atr": 0.25,
    "marketable_pct": 0.001,
    "crypto_stop_limit_atr": 0.5,
    "crypto_entry_cancel_hours": 24,
    "qty_decimals": 9,
    "min_notional_usd": 1.0,
    "max_order_nav_frac": 0.10,
    "max_limit_dev_from_last": 0.05,
    "qty_tolerance": 1e-6,
    "unknown_position_stop_atr": 2.5,
    "late_after_min": 15,
    "max_quote_age_sec": 120,
    "cancel_wait_tries": 20,
    "cancel_wait_pause_sec": 0.5,
    "first_fill_lookback_days": 7,
    "fill_overlap_min": 1,
    "report": {
        "slippage_alert_bps": 10,
        "min_fills": 5,
        "worst_n": 10,
        "dir": "r",
        "weekly": {"day": "sun", "time_et": "18:00"},
    },
})


def _full_cfg() -> MarketTransformerCfg:
    return MarketTransformerCfg(
        layers=6,
        heads=16,
        d=512,
        activation="relu",
        quantiles=DEFAULT_QUANTILES,
        target_quantile=0.7,
        aux_side_weight=0.1,
        min_paper_fills=300,
        fill_rate_tol=0.05,
        lookback_bars=20,
        micro_batch=32,
    )


def _tiny_cfg(lookback_bars: int = 8) -> MarketTransformerCfg:
    return MarketTransformerCfg(
        layers=2,
        heads=4,
        d=32,
        activation="relu",
        quantiles=DEFAULT_QUANTILES,
        target_quantile=0.7,
        aux_side_weight=0.1,
        min_paper_fills=300,
        fill_rate_tol=0.05,
        lookback_bars=lookback_bars,
        micro_batch=16,
    )


def _synthetic_bars(
    n_days: int = 45,
    start: str = "2024-01-02",
    asset_ids: tuple[int, ...] = (1, 2),
) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range(start, periods=n_days, tz="UTC")
    rows = []
    for aid in asset_ids:
        px = 100.0 + 10.0 * aid
        for ts in dates:
            ret = rng.normal(0.0005, 0.012)
            o = px * (1.0 + rng.normal(0.0, 0.003))
            c = max(1.0, px * (1.0 + ret))
            hi = max(o, c) * (1.0 + abs(rng.normal(0.005, 0.003)))
            lo = max(0.5, min(o, c) * (1.0 - abs(rng.normal(0.005, 0.003))))
            vol = float(rng.integers(100_000, 500_000))
            rows.append({
                "asset_id": aid,
                "asset_class": "equity" if aid == 1 else "crypto",
                "ts": ts,
                "open": o,
                "high": hi,
                "low": lo,
                "close": c,
                "volume": vol,
            })
            px = c
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 1. Architecture & Init
def test_architecture_shapes_and_kaiming_ffn_init():
    torch.manual_seed(0)
    cfg = _full_cfg()
    model = MarketTransformer(bar_dim=BAR_DIM, ctx_dim=CTX_DIM, cfg=cfg, dropout=0.1)
    assert len(model.blocks) == 6
    assert model.heads == 16
    assert model.d == 512
    assert model.blocks[0].d_head == 32

    # Verify Kaiming-normal (nonlinearity='relu') init on FFN layers: Var(W) ~= 2 / fan_in.
    for blk in model.blocks:
        assert torch.all(blk.fc1.bias == 0.0)
        assert torch.all(blk.fc2.bias == 0.0)
        expected_var_fc1 = 2.0 / blk.fc1.in_features
        expected_var_fc2 = 2.0 / blk.fc2.in_features
        assert blk.fc1.weight.var().item() == pytest.approx(expected_var_fc1, rel=0.15)
        assert blk.fc2.weight.var().item() == pytest.approx(expected_var_fc2, rel=0.15)

    # Single tiny batch forward pass on CPU (B=2, L=20).
    model.eval()
    bars = torch.randn(2, cfg.lookback_bars, BAR_DIM)
    ctx = torch.randn(2, CTX_DIM)
    side = torch.tensor([0, 1], dtype=torch.long)
    with torch.no_grad():
        pred_q, side_logits = model(bars, ctx, side)
    assert pred_q.shape == (2, 9)
    assert side_logits.shape == (2, 2)
    assert torch.isfinite(pred_q).all()
    assert torch.isfinite(side_logits).all()


# ---------------------------------------------------------------- 2. Losses & Limit Decoder
def test_pinball_loss_exact_numerical():
    # Single sample, two quantiles: q=0.2 and q=0.7.
    # target = 10, pred = [8, 12] -> err = [+2, -2]
    # q=0.2, err=+2 -> max(0.2*2, -0.8*2) = 0.4
    # q=0.7, err=-2 -> max(0.7*-2, -0.3*-2) = 0.6
    # mean = (0.4 + 0.6) / 2 = 0.5
    pred = torch.tensor([[8.0, 12.0]])
    target = torch.tensor([10.0])
    loss = pinball_loss(pred, target, [0.2, 0.7])
    assert loss.item() == pytest.approx(0.5, abs=1e-6)

    # Zero error -> zero loss.
    assert pinball_loss(torch.tensor([[5.0, 5.0]]), torch.tensor([5.0]), [0.1, 0.9]).item() == 0.0


def test_monotonicity_penalty_and_combined_loss():
    sorted_q = torch.tensor([[-0.05, -0.03, -0.01, 0.0, 0.02]])
    assert monotonicity_penalty(sorted_q).item() == pytest.approx(0.0, abs=1e-8)

    crossed_q = torch.tensor([[0.02, -0.01, 0.00]])  # violation at (0->1) = 0.03, (1->2) = 0.0
    assert monotonicity_penalty(crossed_q).item() == pytest.approx(0.015, abs=1e-6)

    side_logits = torch.tensor([[2.0, -1.0]])
    total, parts = market_transformer_loss(
        crossed_q,
        side_logits,
        torch.tensor([-0.01]),
        torch.tensor([0]),
        [0.2, 0.5, 0.8],
        aux_side_weight=0.1,
        non_crossing_weight=2.0,
    )
    assert total.item() == pytest.approx(
        parts["pinball"] + 2.0 * parts["monotonicity"] + 0.1 * parts["aux_side_ce"],
        abs=1e-6,
    )


def test_predict_limit_price_directional_sorting_and_clamping():
    qs = DEFAULT_QUANTILES
    # Buy target distribution (negative moves, unsorted on purpose to test sorting).
    buy_preds = [-0.01, -0.09, -0.05, -0.02, -0.08, -0.04, -0.03, -0.06, -0.07]
    p_buy_70 = predict_limit_price(100.0, "buy", buy_preds, qs, target_quantile=0.7)
    p_buy_90 = predict_limit_price(100.0, "buy", buy_preds, qs, target_quantile=0.9)
    p_buy_30 = predict_limit_price(100.0, "buy", buy_preds, qs, target_quantile=0.3)
    # Sorted: [-0.09, -0.08, -0.07, -0.06, -0.05, -0.04, -0.03, -0.02, -0.01]
    # q70 = -0.03 -> 97.0; q90 = -0.01 -> 99.0; q30 = -0.07 -> 93.0
    assert p_buy_70 == pytest.approx(97.0, abs=1e-6)
    assert p_buy_30 < p_buy_70 < p_buy_90  # higher target_quantile -> higher bid -> higher P(fill)

    # Sell target distribution (positive moves).
    sell_preds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
    p_sell_70 = predict_limit_price(100.0, "sell", sell_preds, qs, target_quantile=0.7)
    p_sell_90 = predict_limit_price(100.0, "sell", sell_preds, qs, target_quantile=0.9)
    p_sell_30 = predict_limit_price(100.0, "sell", sell_preds, qs, target_quantile=0.3)
    # For sell, effective_q = 1 - target_quantile: q70 -> 0.3 -> +0.03 -> 103.0
    assert p_sell_70 == pytest.approx(103.0, abs=1e-6)
    # Higher target_quantile -> lower ask -> higher P(fill)
    assert p_sell_90 < p_sell_70 < p_sell_30

    # Extreme negative & positive predictions are clamped strictly positive and sane.
    extreme_neg = [-2.5] * 9
    p_lo = predict_limit_price(100.0, "buy", extreme_neg, qs, target_quantile=0.7)
    assert p_lo > 0.0
    assert p_lo == pytest.approx(50.0, abs=1e-6)

    extreme_pos = [5.0] * 9
    p_hi = predict_limit_price(100.0, "sell", extreme_pos, qs, target_quantile=0.7)
    assert p_hi == pytest.approx(150.0, abs=1e-6)


# ---------------------------------------------------------------- 3. PIT & Holdout Data Builder
def test_data_builder_pit_holdout_and_features():
    bars_df = _synthetic_bars(n_days=40, start="2024-01-02", asset_ids=(1,))
    holdout = HoldoutCfg(start=date(2024, 2, 15), unlock=False)

    # filter_holdout=True excludes any row with decision_date or known_date >= holdout.start.
    filtered = build_samples_from_bars(
        bars_df, lookback_bars=8, holdout=holdout, filter_holdout=True
    )
    assert len(filtered) > 0
    assert filtered.bars.shape[1:] == (8, BAR_DIM)
    assert filtered.context.shape[1] == CTX_DIM
    assert (filtered.decision_dates < np.datetime64("2024-02-15", "D")).all()
    assert (filtered.known_dates < np.datetime64("2024-02-15", "D")).all()

    # Exact target formula check on first buy/sell pair.
    buy_mask = filtered.side == 0
    sell_mask = filtered.side == 1
    np.testing.assert_allclose(
        filtered.target[buy_mask],
        (filtered.next_lows[buy_mask] - filtered.ref_closes[buy_mask])
        / filtered.ref_closes[buy_mask],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        filtered.target[sell_mask],
        (filtered.next_highs[sell_mask] - filtered.ref_closes[sell_mask])
        / filtered.ref_closes[sell_mask],
        rtol=1e-5,
    )

    # filter_holdout=False refuses holdout rows loudly with HoldoutError.
    with pytest.raises(HoldoutError):
        build_samples_from_bars(bars_df, lookback_bars=8, holdout=holdout, filter_holdout=False)

    # Quote & crypto L2 feature extraction sanity.
    sp, imb, avail = extract_quote_features(bid=99.9, ask=100.1, bid_size=300, ask_size=100)
    assert avail == 1.0
    assert sp == pytest.approx(20.0, rel=1e-4)
    assert imb == pytest.approx(0.5, abs=1e-6)
    assert extract_quote_features(bid=101.0, ask=100.0) == (0.0, 0.0, 0.0)

    l2_feats = extract_l2_features(
        bids=[{"p": 50000.0, "s": 2.0}, {"p": 49990.0, "s": 1.0}],
        asks=[{"p": 50010.0, "s": 1.0}, {"p": 50020.0, "s": 1.0}],
    )
    assert l2_feats[2] == 1.0  # l2_available
    assert l2_feats[0] > 0.0  # spread_bps
    assert l2_feats[1] == pytest.approx((3.0 - 2.0) / 5.0, abs=1e-6)

    ctx = build_context_vector(
        ref_close=50000.0,
        atr=1000.0,
        rvol=0.02,
        notional=25_000.0,
        adv=50_000_000.0,
        asset_class="crypto",
        quote={"bid": 49995.0, "ask": 50005.0, "bid_size": 2.0, "ask_size": 2.0},
        l2={"bids": [{"p": 49995.0, "s": 3.0}], "asks": [{"p": 50005.0, "s": 1.0}]},
    )
    assert ctx.shape == (CTX_DIM,)
    assert np.isfinite(ctx).all()
    assert ctx[3] == 1.0  # is_crypto
    assert ctx[7] == 1.0  # quote_available
    assert ctx[10] == 1.0  # l2_available


# ---------------------------------------------------------------- 4. EXP-009 Gate
def test_exp009_gate_boundaries():
    cfg = _full_cfg()  # fill_rate_tol=0.05, min_paper_fills=300

    # Passing case (exact boundary on tol and fills, strictly lower slippage).
    assert passes_exp009_gate(0.75, 0.70, -12.0, -10.0, 300, cfg) is True
    assert passes_exp009_gate(0.65, 0.70, -10.1, -10.0, 500, cfg) is True

    # Failing fill_rate_tol (> 0.05 away from target).
    assert passes_exp009_gate(0.751, 0.70, -12.0, -10.0, 300, cfg) is False
    assert passes_exp009_gate(0.649, 0.70, -12.0, -10.0, 300, cfg) is False

    # Failing slippage (equal or higher than q70).
    assert passes_exp009_gate(0.70, 0.70, -10.0, -10.0, 300, cfg) is False
    assert passes_exp009_gate(0.70, 0.70, -9.5, -10.0, 300, cfg) is False

    # Failing paper fills (< 300).
    assert passes_exp009_gate(0.70, 0.70, -12.0, -10.0, 299, cfg) is False

    # Non-finite input.
    assert passes_exp009_gate(float("nan"), 0.70, -12.0, -10.0, 300, cfg) is False

    # evaluate_exp009 bar-touch calculation.
    res = evaluate_exp009(
        pred_limits=[99.0, 99.0, 101.0, 101.0],
        q70_limits=[99.5, 99.5, 100.5, 100.5],
        ref_closes=[100.0, 100.0, 100.0, 100.0],
        next_lows=[98.5, 99.2, 99.0, 99.0],
        next_highs=[100.5, 100.5, 101.5, 100.8],
        sides=[0, 0, 1, 1],
        target_fill_rate=0.50,
        n_paper_fills=350,
        cfg=cfg,
    )
    assert res.mt_fill_rate == pytest.approx(0.50)
    assert res.q70_fill_rate == pytest.approx(1.0)
    assert res.mt_slippage_bps == pytest.approx(-100.0)
    assert res.q70_slippage_bps == pytest.approx(-50.0)
    assert res.passed is True
    assert res.reasons == ()


# ---------------------------------------------------------------- 5. Executor q70 Fallback
def _po(side: str = "buy", notional: float = 1000.0, reason: Reason = Reason.REBAL_SIZING):
    return ProposedOrder(1, "AAA", side, 0.0, 0.05, notional, reason, 5)


def _price(o: ProposedOrder, **kw):
    args = dict(
        symbol="AAA",
        asset_class="equity",
        prior_close=D("100"),
        atr=D("2"),
        bid=D("99.9"),
        ask=D("100.1"),
        last=D("100"),
        nav=D("100000"),
        held_qty=None,
        cfg=EXEC_CFG,
    )
    args.update(kw)
    return price_order(o, **args)


def test_executor_pricing_override_and_q70_fallback():
    baseline = _price(_po("buy"))
    assert isinstance(baseline, PricedOrder)
    assert baseline.limit_price == entry_limit("buy", D("100"), D("2"), EXEC_CFG.entry_limit_atr)

    # Valid override is used and rounded down for buy limit.
    overridden = _price(_po("buy"), limit_price_override=99.129)
    assert isinstance(overridden, PricedOrder)
    assert overridden.limit_price == D("99.12")

    # Override via callable works too.
    via_fn = _price(_po("sell"), limit_price_fn=lambda: 100.711)
    assert isinstance(via_fn, PricedOrder)
    assert via_fn.limit_price == D("100.72")

    # Override still goes through max_limit_dev_from_last sanity check.
    too_far = _price(_po("buy"), limit_price_override=80.0)
    assert isinstance(too_far, Reject)
    assert too_far.reason is Reason.BLOCK_SANITY

    # Invalid overrides (None, <=0, NaN, inf, bool, raising fn) fall back 100% identically to q70.
    for bad in (None, 0, -5.0, float("nan"), float("inf"), True):
        res = _price(_po("buy"), limit_price_override=bad)
        assert res == baseline

    def _boom():
        raise RuntimeError("model failed")

    assert _price(_po("buy"), limit_price_fn=_boom) == baseline
    assert _price(_po("buy"), limit_price_fn=lambda: None) == baseline
    assert _price(_po("buy"), limit_price_fn=lambda: -10.0) == baseline

    # URGENT orders NEVER use override and never invoke limit_price_fn.
    called = False

    def _should_not_run():
        nonlocal called
        called = True
        return 99.0

    urgent = _price(
        _po("sell", reason=Reason.STOP_HARD),
        limit_price_override=100.5,
        limit_price_fn=_should_not_run,
    )
    assert not called
    assert isinstance(urgent, PricedOrder)
    assert urgent.urgent
    expected_mkt = marketable_limit("sell", D("99.9"), D("100.1"), EXEC_CFG.marketable_pct)
    assert urgent.limit_price == D("99.81")
    assert expected_mkt < urgent.limit_price


def test_limit_price_for_order_stub_and_error_fallback():
    settings = load_settings(profile="dev")

    # None connection -> None (fallback).
    assert limit_price_for_order(None, settings, 1, "buy", 100.0) is None

    # Stub active -> None (fallback).
    with patch("qt.models.market_transformer.job.registry.active") as mock_active:
        mock_active.return_value = (stub_name(SLOT_NAME), STUB_VERSION)
        assert limit_price_for_order(object(), settings, 1, "buy", 100.0) is None

        # Active model points to missing dir -> catches error and returns None (fallback).
        mock_active.return_value = ("market_transformer", 99)
        assert (
            limit_price_for_order(
                object(), settings, 1, "buy", 100.0, root=Path("/nonexistent_mt_dir_12345")
            )
            is None
        )


# ---------------------------------------------------------------- 6. Tiny End-to-End CPU Train
def test_tiny_end_to_end_cpu_train_save_load_and_infer(tmp_path: Path):
    settings = load_settings(profile="dev")
    slot_cfg = settings.config.models.for_slot(SLOT_NAME)
    mt_cfg = _tiny_cfg(lookback_bars=8)
    holdout = HoldoutCfg(start=date(2025, 1, 1), unlock=False)

    bars_df = _synthetic_bars(n_days=45, start="2024-01-02", asset_ids=(1, 2))
    data = build_samples_from_bars(
        bars_df, lookback_bars=mt_cfg.lookback_bars, holdout=holdout, filter_holdout=True
    )
    assert len(data) >= 40

    # Split into train_idx / test_idx chronologically.
    n = len(data)
    split_pt = int(n * 0.8)
    train_idx = np.arange(0, split_pt)
    test_idx = np.arange(split_pt, n)

    res = train_fold(
        data,
        train_idx,
        test_idx,
        mt_cfg,
        slot_cfg,
        holdout,
        device="cpu",
        seed=7,
        max_epochs=2,
        batch_size=16,
    )
    assert math.isfinite(res.best_val_loss)
    assert res.oof_quantiles is not None and res.oof_quantiles.shape == (len(test_idx), 9)
    assert res.oof_side_logits is not None and res.oof_side_logits.shape == (len(test_idx), 2)
    assert all(v.device.type == "cpu" for v in res.best_state.values())

    # Save and reload artifacts.
    art_dir = tmp_path / "market_transformer" / "1"
    save_artifacts(art_dir, res.best_state, res.scaler, mt_cfg)
    model_loaded, scaler_loaded, cfg_loaded = load_artifacts(art_dir)
    assert isinstance(scaler_loaded, BarContextScaler)
    assert cfg_loaded == mt_cfg
    assert isinstance(model_loaded, MarketTransformer)

    # End-to-end live hook with mocked active registry & in-memory bars.
    asset1_bars = bars_df[bars_df["asset_id"] == 1].tail(12).reset_index(drop=True)
    ref_px = float(asset1_bars["close"].iloc[-1])
    with patch(
        "qt.models.market_transformer.job.registry.active",
        return_value=("market_transformer", 1),
    ):
        pred_buy = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="buy",
            ref_price=ref_px,
            asof=datetime(2024, 3, 15, 20, 0, tzinfo=UTC),
            notional=1000.0,
            quote={"bid": ref_px - 0.05, "ask": ref_px + 0.05, "bid_size": 100, "ask_size": 100},
            bars=asset1_bars,
            root=tmp_path,
        )
        pred_sell = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="sell",
            ref_price=ref_px,
            asof=datetime(2024, 3, 15, 20, 0, tzinfo=UTC),
            notional=1000.0,
            bars=asset1_bars,
            root=tmp_path,
        )

    assert pred_buy is not None and 0.5 * ref_px <= pred_buy <= 1.5 * ref_px
    assert pred_sell is not None and 0.5 * ref_px <= pred_sell <= 1.5 * ref_px


# ---------------------------------------------------------------- 7. Untrained Context Mask & q80
def test_untrained_quote_and_l2_context_columns_masked_in_live_inference(tmp_path: Path):
    """Wide live IEX spreads (e.g. 620 bps on INTU) and L2 snapshots must not multiply into
    untrained ctx_proj weights when quote/L2 columns were constant-zero during training."""
    from qt.models.market_transformer.job import clear_artifact_cache
    from qt.models.train.scaler import Scaler

    clear_artifact_cache()
    settings = load_settings(profile="dev")
    assert settings.config.models.market_transformer.target_quantile == pytest.approx(0.8)

    mt_cfg = MarketTransformerCfg(
        layers=2,
        heads=4,
        d=32,
        activation="relu",
        quantiles=DEFAULT_QUANTILES,
        target_quantile=0.7,  # saved checkpoint had 0.7; live settings override to 0.8
        target_mode="favorable",
        aux_side_weight=0.0,
        min_paper_fills=300,
        fill_rate_tol=0.05,
        lookback_bars=8,
        micro_batch=16,
    )
    torch.manual_seed(19)
    model = MarketTransformer(bar_dim=BAR_DIM, ctx_dim=CTX_DIM, cfg=mt_cfg, dropout=0.0)
    # Deliberately set huge random weights on untrained context cols (col 2 and cols 5..13)
    # so any unmasked OOD input like q_sp=620 bps would wildly distort the predicted limit.
    with torch.no_grad():
        model.ctx_proj.weight[:, 2] = 25.0
        model.ctx_proj.weight[:, 5:14] = -50.0

    # Scaler trained on daily OHLCV only: cols 0,1,3,4 have real stats; col 2 and cols 5..13
    # were identically 0.0 -> mean=0.0, std=1.0.
    ctx_mean = np.zeros(CTX_DIM, dtype=np.float64)
    ctx_std = np.ones(CTX_DIM, dtype=np.float64)
    ctx_mean[0], ctx_std[0] = 0.02, 0.01  # atr_pct
    ctx_mean[1], ctx_std[1] = 0.015, 0.008  # rvol_20
    ctx_mean[3], ctx_std[3] = 0.20, 0.40  # is_crypto
    ctx_mean[4], ctx_std[4] = 0.10, 0.30  # is_etf
    scaler = BarContextScaler(
        bar_scaler=Scaler(
            mean=np.zeros(BAR_DIM, dtype=np.float64),
            std=np.ones(BAR_DIM, dtype=np.float64),
        ),
        ctx_scaler=Scaler(mean=ctx_mean, std=ctx_std),
    )

    expected_mask = np.array(
        [False, False, True, False, False, True, True, True, True, True, True, True, True, True]
    )
    np.testing.assert_array_equal(scaler.untrained_ctx_mask, expected_mask)

    art_dir = tmp_path / "market_transformer" / "1"
    save_artifacts(art_dir, model.state_dict(), scaler, mt_cfg)

    bars_df = _synthetic_bars(n_days=15, start="2024-01-02", asset_ids=(1,))
    ref_px = 276.93
    # 620 bps spread around 276.93: ask - bid = 0.062 * 276.93 = 17.16966
    half_sp = 0.5 * 0.062 * ref_px
    wide_quote = {
        "bid": ref_px - half_sp,
        "ask": ref_px + half_sp,
        "bid_size": 1,
        "ask_size": 500,
    }
    sp_bps, _, _ = extract_quote_features(
        wide_quote["bid"], wide_quote["ask"], wide_quote["bid_size"], wide_quote["ask_size"]
    )
    assert sp_bps == pytest.approx(620.0, rel=1e-3)

    wide_l2 = {
        "bids": [{"p": ref_px - half_sp, "s": 10.0}],
        "asks": [{"p": ref_px + half_sp, "s": 250.0}],
    }

    with patch(
        "qt.models.market_transformer.job.registry.active",
        return_value=("market_transformer", 1),
    ):
        clean_px = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="buy",
            ref_price=ref_px,
            asof=datetime(2024, 3, 15, 20, 0, tzinfo=UTC),
            notional=0.0,
            quote=None,
            l2=None,
            bars=bars_df,
            root=tmp_path,
        )
        ood_px = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="buy",
            ref_price=ref_px,
            asof=datetime(2024, 3, 15, 20, 0, tzinfo=UTC),
            notional=258.0,
            quote=wide_quote,
            l2=wide_l2,
            bars=bars_df,
            root=tmp_path,
        )
        q70_px = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="buy",
            ref_price=ref_px,
            asof=datetime(2024, 3, 15, 20, 0, tzinfo=UTC),
            quote=None,
            bars=bars_df,
            target_quantile=0.7,
            root=tmp_path,
        )

    assert clean_px is not None and ood_px is not None and q70_px is not None
    assert ood_px == pytest.approx(clean_px, abs=1e-9)
    # Live settings default target_quantile=0.8 bids >= q70 on favorable buy distribution
    assert clean_px >= q70_px - 1e-9
    clear_artifact_cache()


def test_retrained_quote_and_l2_columns_remain_active_automatically():
    """If a future retrained scaler has real non-zero mean or non-1.0 std on quote/L2 columns,
    BarContextScaler leaves them active in both numpy transform and torch batch scaling."""
    from qt.models.train.scaler import Scaler

    ctx_mean = np.zeros(CTX_DIM, dtype=np.float64)
    ctx_std = np.ones(CTX_DIM, dtype=np.float64)
    # Simulate quote columns trained (col 5 mean>0, col 6 mean==0 but std!=1, col 7 binary)
    ctx_mean[5], ctx_std[5] = 8.0, 4.0  # spread_bps
    ctx_mean[6], ctx_std[6] = 0.0, 0.45  # quote_imbalance (zero mean, non-unit std!)
    ctx_mean[7], ctx_std[7] = 0.75, 0.433  # quote_available
    # L2 cols 8..13 remain untrained (mean=0, std=1)

    scaler = BarContextScaler(
        bar_scaler=Scaler(np.zeros(BAR_DIM), np.ones(BAR_DIM)),
        ctx_scaler=Scaler(ctx_mean, ctx_std),
    )
    assert not scaler.untrained_ctx_mask[5]
    assert not scaler.untrained_ctx_mask[6]
    assert not scaler.untrained_ctx_mask[7]
    assert np.all(scaler.untrained_ctx_mask[8:14])

    bars = np.zeros((1, 4, BAR_DIM), dtype=np.float32)
    ctx = np.zeros((1, CTX_DIM), dtype=np.float32)
    ctx[0, 5] = 16.0  # -> (16 - 8) / 4 = +2.0 (active!)
    ctx[0, 6] = 0.90  # -> (0.90 - 0) / 0.45 = +2.0 (active!)
    ctx[0, 8] = 500.0  # -> untrained L2 spread -> masked to 0.0!

    _, c_z = scaler.transform(bars, ctx)
    assert c_z[0, 5] == pytest.approx(2.0, abs=1e-6)
    assert c_z[0, 6] == pytest.approx(2.0, abs=1e-6)
    assert c_z[0, 8] == pytest.approx(0.0, abs=1e-9)

    bm, bs, cm, cs = scaler.to_torch_params("cpu")
    _, c_t = BarContextScaler.scale_batch_torch(
        torch.from_numpy(bars), torch.from_numpy(ctx), bm, bs, cm, cs
    )
    np.testing.assert_allclose(c_t.numpy(), c_z, atol=1e-6)
