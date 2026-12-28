"""Wave 4 unit tests for Phase 10b Market Transformer fixes."""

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
from qt.execution.pricing import PricedOrder, entry_limit, price_order
from qt.models.market_transformer.data import (
    BAR_DIM,
    CTX_DIM,
    BarContextScaler,
    TorchMarketDataset,
    build_samples_from_bars,
)
from qt.models.market_transformer.job import (
    _ARTIFACT_CACHE,
    SLOT_NAME,
    _fit_one,
    _make_warmup_cosine_scheduler,
    limit_price_for_order,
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
from qt.rules.reasons import Reason
from qt.rules.types import ProposedOrder

DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _wave4_tiny_cfg(
    *,
    lookback_bars: int = 8,
    target_mode: str = "favorable",
    aux_side_weight: float = 0.0,
    warmup_frac: float = 0.1,
) -> MarketTransformerCfg:
    return MarketTransformerCfg(
        layers=2,
        heads=4,
        d=32,
        activation="relu",
        quantiles=DEFAULT_QUANTILES,
        target_quantile=0.7,
        target_mode=target_mode,
        aux_side_weight=aux_side_weight,
        warmup_frac=warmup_frac,
        min_paper_fills=300,
        fill_rate_tol=0.05,
        lookback_bars=lookback_bars,
        target_clip=0.25,
        micro_batch=16,
    )


def _synthetic_bars(
    n_days: int = 45,
    start: str = "2024-01-02",
    asset_ids: tuple[int, ...] = (1, 2),
) -> pd.DataFrame:
    rng = np.random.default_rng(77)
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
            rows.append(
                {
                    "asset_id": aid,
                    "asset_class": "equity" if aid == 1 else "crypto",
                    "ts": ts,
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "volume": vol,
                }
            )
            px = c
    return pd.DataFrame(rows)


def test_favorable_target_mode_nonnegative_and_clipped():
    dates = pd.bdate_range("2024-01-02", periods=10, tz="UTC")
    rows = []
    # Construct deterministic bars where day 7 -> day 8 is a gap-up (low > ref_close)
    # and day 8 -> day 9 is a gap-down (high < ref_close).
    for idx, ts in enumerate(dates):
        if idx < 8:
            o, h, lo, c = 100.0, 102.0, 98.0, 100.0
        elif idx == 8:
            # Gap up: next_low = 101 > ref_close 100 -> buy y_fav = 0.0, sell y_fav = 0.05
            o, h, lo, c = 102.0, 105.0, 101.0, 104.0
        else:
            # Gap down: next_high = 103 < ref_close 104 -> sell y_fav = 0.0
            o, h, lo, c = 100.0, 103.0, 95.0, 96.0
        rows.append(
            {
                "asset_id": 1,
                "asset_class": "equity",
                "ts": ts,
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": 100_000.0,
            }
        )
    df = pd.DataFrame(rows)
    data = build_samples_from_bars(
        df, lookback_bars=5, target_clip=0.25, target_mode="favorable"
    )
    assert data.target_mode == "favorable"
    assert len(data) == 10  # 5 valid decision days x 2 sides
    assert np.all(data.target >= 0.0)
    assert np.all(data.target <= 0.25)

    buy_mask = data.side == 0
    sell_mask = data.side == 1
    buy_raw = (data.ref_closes[buy_mask] - data.next_lows[buy_mask]) / data.ref_closes[buy_mask]
    sell_raw = (
        data.next_highs[sell_mask] - data.ref_closes[sell_mask]
    ) / data.ref_closes[sell_mask]
    expected_buy = np.clip(np.maximum(0.0, buy_raw), 0.0, 0.25)
    expected_sell = np.clip(np.maximum(0.0, sell_raw), 0.0, 0.25)
    np.testing.assert_allclose(data.target[buy_mask], expected_buy, rtol=1e-6)
    np.testing.assert_allclose(data.target[sell_mask], expected_sell, rtol=1e-6)
    # Gap-up day buy y_fav == 0.0, gap-down day sell y_fav == 0.0
    assert data.target[buy_mask][-2] == pytest.approx(0.0, abs=1e-7)
    assert data.target[sell_mask][-1] == pytest.approx(0.0, abs=1e-7)


def test_predict_limit_price_favorable_mode_and_pricing_consistency():
    qs = DEFAULT_QUANTILES
    fav_preds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]

    # Buy: effective_q = 1 - target_quantile -> limit = ref * (1 - fav)
    p_buy_70 = predict_limit_price(
        100.0, "buy", fav_preds, qs, target_quantile=0.7, target_mode="favorable"
    )
    p_buy_90 = predict_limit_price(
        100.0, "buy", fav_preds, qs, target_quantile=0.9, target_mode="favorable"
    )
    p_buy_30 = predict_limit_price(
        100.0, "buy", fav_preds, qs, target_quantile=0.3, target_mode="favorable"
    )
    assert p_buy_70 == pytest.approx(97.0, abs=1e-6)
    assert p_buy_90 == pytest.approx(99.0, abs=1e-6)
    assert p_buy_30 == pytest.approx(93.0, abs=1e-6)
    assert p_buy_30 < p_buy_70 < p_buy_90 < 100.0

    # Sell: effective_q = 1 - target_quantile -> limit = ref * (1 + fav)
    p_sell_70 = predict_limit_price(
        100.0, "sell", fav_preds, qs, target_quantile=0.7, target_mode="favorable"
    )
    p_sell_90 = predict_limit_price(
        100.0, "sell", fav_preds, qs, target_quantile=0.9, target_mode="favorable"
    )
    p_sell_30 = predict_limit_price(
        100.0, "sell", fav_preds, qs, target_quantile=0.3, target_mode="favorable"
    )
    assert p_sell_70 == pytest.approx(103.0, abs=1e-6)
    assert p_sell_90 == pytest.approx(101.0, abs=1e-6)
    assert p_sell_30 == pytest.approx(107.0, abs=1e-6)
    assert 100.0 < p_sell_90 < p_sell_70 < p_sell_30

    # Consistency with qt.execution.pricing.entry_limit and price_order
    assert p_buy_70 < 100.0 and entry_limit("buy", D("100"), D("2"), 0.25) < D("100")
    assert p_sell_70 > 100.0 and entry_limit("sell", D("100"), D("2"), 0.25) > D("100")

    exec_cfg = ExecutionCfg.model_validate(
        {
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
        }
    )
    po_buy = ProposedOrder(1, "AAA", "buy", 0.0, 0.05, 1000.0, Reason.REBAL_SIZING, 5)
    priced = price_order(
        po_buy,
        symbol="AAA",
        asset_class="equity",
        prior_close=D("100"),
        atr=D("2"),
        bid=D("99.9"),
        ask=D("100.1"),
        last=D("100"),
        nav=D("100000"),
        held_qty=None,
        cfg=exec_cfg,
        limit_price_override=p_buy_70,
    )
    assert isinstance(priced, PricedOrder)
    assert priced.limit_price == D("97.00")


def test_monotone_quantile_head_non_crossing_and_nonnegative():
    torch.manual_seed(11)
    cfg_fav = _wave4_tiny_cfg(target_mode="favorable", aux_side_weight=0.0)
    model_fav = MarketTransformer(bar_dim=BAR_DIM, ctx_dim=CTX_DIM, cfg=cfg_fav, dropout=0.0)
    model_fav.eval()

    bars = torch.randn(16, cfg_fav.lookback_bars, BAR_DIM) * 5.0
    ctx = torch.randn(16, CTX_DIM) * 5.0
    side = torch.randint(0, 2, (16,))
    with torch.no_grad():
        pred_q, side_logits = model_fav(bars, ctx, side)

    assert pred_q.shape == (16, 9)
    assert torch.all(pred_q >= 0.0)
    assert torch.all(pred_q[:, 1:] >= pred_q[:, :-1])
    assert monotonicity_penalty(pred_q).item() == pytest.approx(0.0, abs=1e-9)
    assert model_fav.side_head is None
    assert torch.all(side_logits == 0.0)

    # Legacy signed mode is still strictly non-crossing even if q0 is negative.
    cfg_signed = _wave4_tiny_cfg(target_mode="signed", aux_side_weight=0.0)
    model_signed = MarketTransformer(bar_dim=BAR_DIM, ctx_dim=CTX_DIM, cfg=cfg_signed, dropout=0.0)
    with torch.no_grad():
        model_signed.quantile_head.bias[0] = -3.0
        pred_s, _ = model_signed(bars, ctx, side)
    assert torch.any(pred_s[:, 0] < 0.0)
    assert torch.all(pred_s[:, 1:] >= pred_s[:, :-1])
    assert monotonicity_penalty(pred_s).item() == pytest.approx(0.0, abs=1e-9)


def test_side_emb_direct_fusion_into_pooled():
    torch.manual_seed(3)
    cfg = _wave4_tiny_cfg(target_mode="favorable", aux_side_weight=0.0)
    model = MarketTransformer(bar_dim=BAR_DIM, ctx_dim=CTX_DIM, cfg=cfg, dropout=0.0)
    model.eval()

    # Zero out all encoder block output projections so x[:, 0] == ctx_tok regardless of side_tok.
    # Any difference between side=0 and side=1 must come from direct side_emb fusion into pooled.
    with torch.no_grad():
        for blk in model.blocks:
            blk.out_proj.weight.zero_()
            blk.out_proj.bias.zero_()
            blk.fc2.weight.zero_()
            blk.fc2.bias.zero_()

        bars = torch.randn(1, cfg.lookback_bars, BAR_DIM).expand(2, -1, -1).clone()
        ctx = torch.randn(1, CTX_DIM).expand(2, -1).clone()
        side = torch.tensor([0, 1], dtype=torch.long)
        pred_q, _ = model(bars, ctx, side)

    assert not torch.allclose(pred_q[0], pred_q[1], atol=1e-5)


def test_aux_side_loss_omitted_when_weight_zero():
    pred_q = torch.tensor([[0.01, 0.02, 0.03]], requires_grad=True)
    side_logits = torch.tensor([[10.0, -10.0]], requires_grad=True)
    target = torch.tensor([0.02])
    side = torch.tensor([1])  # intentionally wrong side logit

    total, parts = market_transformer_loss(
        pred_q,
        side_logits,
        target,
        side,
        [0.2, 0.5, 0.8],
        aux_side_weight=0.0,
        non_crossing_weight=1.0,
        return_parts=True,
    )
    pb = pinball_loss(pred_q, target, [0.2, 0.5, 0.8])
    assert total.item() == pytest.approx(pb.item(), abs=1e-7)
    assert parts["aux_side_ce"] == 0.0

    total.backward()
    assert side_logits.grad is None

    # return_parts=False avoids .item() dict construction
    total_fast, empty_parts = market_transformer_loss(
        pred_q.detach(),
        side_logits.detach(),
        target,
        side,
        [0.2, 0.5, 0.8],
        aux_side_weight=0.0,
        return_parts=False,
    )
    assert empty_parts == {}
    assert total_fast.item() == pytest.approx(pb.item(), abs=1e-7)


def test_warmup_cosine_schedule_and_models_yaml_defaults():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=3.0e-4)
    sched = _make_warmup_cosine_scheduler(opt, total_steps=100, warmup_frac=0.1)

    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    # Linear warmup over first 10 steps up to peak 3e-4
    assert lrs[0] == pytest.approx(3.0e-5, rel=1e-5)
    assert lrs[4] < lrs[9]
    assert lrs[9] == pytest.approx(3.0e-4, rel=1e-5)
    # Cosine decay afterward down toward 0
    assert lrs[10] == pytest.approx(3.0e-4, rel=1e-5)
    assert lrs[55] == pytest.approx(1.5e-4, rel=1e-2)
    assert lrs[-1] < 1e-5

    # Verify configs/models.yaml Wave 4 keys load cleanly
    settings = load_settings(profile="dev")
    mt_cfg = settings.config.models.market_transformer
    slot_cfg = settings.config.models.for_slot(SLOT_NAME)
    assert mt_cfg.target_mode == "favorable"
    assert mt_cfg.aux_side_weight == 0.0
    assert mt_cfg.warmup_frac == pytest.approx(0.1)
    assert slot_cfg.lr <= 3.0e-4
    assert slot_cfg.max_epochs == 12
    assert slot_cfg.patience == 3


def test_unique_window_storage_and_on_device_scaling():
    df = _synthetic_bars(n_days=35, asset_ids=(1, 2))
    data = build_samples_from_bars(df, lookback_bars=8, target_mode="favorable")
    assert data.window_idx is not None
    # Unique windows stored once (half of buy+sell sample count)
    assert data.bars.shape[0] * 2 == len(data)
    assert data.context.shape[0] * 2 == len(data)
    assert np.array_equal(data.window_idx[0::2], data.window_idx[1::2])

    # Subset preserves deduplication
    sub = data.subset(np.arange(0, 10))
    assert sub.window_idx is not None
    assert sub.bars.shape[0] == 5
    assert len(sub) == 10

    # TorchMarketDataset supports window_idx without duplicating windows
    ds = TorchMarketDataset(data.bars, data.context, data.side, data.target, data.window_idx)
    assert len(ds) == len(data)
    b0, c0, s0, _ = ds[0]
    b1, c1, s1, _ = ds[1]
    assert torch.equal(b0, b1)
    assert torch.equal(c0, c1)
    assert int(s0.item()) == 0 and int(s1.item()) == 1

    # Chunked indexed scaler fit & on-device float32 batch scaling match legacy transform
    uniq_idx = np.unique(data.sample_window_idx(np.arange(0, 20)))
    sc_indexed = BarContextScaler.fit(data.bars, data.context, indices=uniq_idx, chunk_size=3)
    sc_direct = BarContextScaler.fit(data.bars[uniq_idx], data.context[uniq_idx])
    np.testing.assert_allclose(sc_indexed.bar_scaler.mean, sc_direct.bar_scaler.mean, rtol=1e-6)
    np.testing.assert_allclose(sc_indexed.bar_scaler.std, sc_direct.bar_scaler.std, rtol=1e-6)
    np.testing.assert_allclose(sc_indexed.ctx_scaler.mean, sc_direct.ctx_scaler.mean, rtol=1e-6)
    np.testing.assert_allclose(sc_indexed.ctx_scaler.std, sc_direct.ctx_scaler.std, rtol=1e-6)

    ref_b, ref_c = sc_indexed.transform(data.bars[uniq_idx], data.context[uniq_idx])
    bm, bs, cm, cs = sc_indexed.to_torch_params("cpu")
    got_b, got_c = BarContextScaler.scale_batch_torch(
        torch.from_numpy(data.bars[uniq_idx]),
        torch.from_numpy(data.context[uniq_idx]),
        bm,
        bs,
        cm,
        cs,
    )
    np.testing.assert_allclose(got_b.numpy(), ref_b, atol=1e-5)
    np.testing.assert_allclose(got_c.numpy(), ref_c, atol=1e-5)


def test_lookback_split_jump_filter():
    # 30 days of equity prices with a 2-for-1 unadjusted split on day index 15 (100 -> 50).
    dates = pd.bdate_range("2024-01-02", periods=30, tz="UTC")
    eq_rows = []
    cr_rows = []
    for i, ts in enumerate(dates):
        px = 100.0 if i < 15 else 50.0
        rec = {
            "ts": ts,
            "open": px,
            "high": px * 1.01,
            "low": px * 0.99,
            "close": px,
            "volume": 100_000.0,
        }
        eq_rows.append({"asset_id": 1, "asset_class": "equity", **rec})
        cr_rows.append({"asset_id": 2, "asset_class": "crypto", **rec})

    lookback = 5
    eq_data = build_samples_from_bars(
        pd.DataFrame(eq_rows), lookback_bars=lookback, target_mode="favorable"
    )
    # Split jump is at index 15 (transition 14 -> 15).
    # Any sample i whose [start .. i+1] includes index 15 (i.e. i in [14 .. 19]) must be excluded.
    # Valid decision indices i in range(4, 29): 4..13 (10 days) and 20..28 (9 days) = 19 days.
    valid_pos = list(range(4, 14)) + list(range(20, 29))
    expected_days = set(
        dates[valid_pos].tz_convert(None).normalize().to_numpy(dtype="datetime64[D]")
    )
    got_days = set(eq_data.decision_dates)
    assert got_days == expected_days
    assert eq_data.bars.shape[0] == 19

    # Crypto is NOT filtered by equity/ETF split-jump check
    cr_data = build_samples_from_bars(
        pd.DataFrame(cr_rows), lookback_bars=lookback, target_mode="favorable"
    )
    assert cr_data.bars.shape[0] == 25  # all range(4, 29)


def test_fit_one_and_artifact_cache_cap(tmp_path: Path):
    settings = load_settings(profile="dev")
    slot_cfg = settings.config.models.for_slot(SLOT_NAME)
    mt_cfg = _wave4_tiny_cfg(lookback_bars=8, target_mode="favorable", aux_side_weight=0.0)
    holdout = HoldoutCfg(start=date(2025, 1, 1), unlock=False)

    df = _synthetic_bars(n_days=45, asset_ids=(1, 2))
    data = build_samples_from_bars(
        df, lookback_bars=mt_cfg.lookback_bars, holdout=holdout, target_mode="favorable"
    )
    n = len(data)
    split_pt = int(n * 0.8)
    fit_idx = np.arange(0, int(split_pt * 0.8))
    val_idx = np.arange(int(split_pt * 0.8), split_pt)

    best_state, scaler, best_val, epochs_run = _fit_one(
        data,
        fit_idx,
        val_idx,
        mt_cfg,
        slot_cfg,
        device="cpu",
        seed=5,
        max_epochs=2,
        batch_size=8,
    )
    assert math.isfinite(best_val)
    assert epochs_run >= 1
    assert "side_head.weight" not in best_state

    # train_fold produces strictly non-negative monotone OOF quantiles
    res = train_fold(
        data,
        np.arange(0, split_pt),
        np.arange(split_pt, n),
        mt_cfg,
        slot_cfg,
        holdout,
        device="cpu",
        seed=5,
        max_epochs=2,
        batch_size=16,
    )
    assert res.oof_quantiles is not None
    assert np.all(res.oof_quantiles >= 0.0)
    assert np.all(res.oof_quantiles[:, 1:] >= res.oof_quantiles[:, :-1])

    # Cap _ARTIFACT_CACHE to at most 1 entry
    _ARTIFACT_CACHE.clear()
    dir_v1 = tmp_path / "market_transformer" / "1"
    dir_v2 = tmp_path / "market_transformer" / "2"
    save_artifacts(dir_v1, res.best_state, res.scaler, mt_cfg)
    save_artifacts(dir_v2, res.best_state, res.scaler, mt_cfg)

    asset1_bars = df[df["asset_id"] == 1].tail(12).reset_index(drop=True)
    ref_px = float(asset1_bars["close"].iloc[-1])

    with patch(
        "qt.models.market_transformer.job.registry.active",
        return_value=("market_transformer", 1),
    ):
        p1 = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="buy",
            ref_price=ref_px,
            asof=datetime(2024, 3, 15, 20, 0, tzinfo=UTC),
            bars=asset1_bars,
            root=tmp_path,
        )
    assert p1 is not None and 0.5 * ref_px <= p1 <= ref_px
    assert len(_ARTIFACT_CACHE) == 1
    assert dir_v1 in _ARTIFACT_CACHE

    with patch(
        "qt.models.market_transformer.job.registry.active",
        return_value=("market_transformer", 2),
    ):
        p2 = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="sell",
            ref_price=ref_px,
            asof=datetime(2024, 3, 15, 20, 0, tzinfo=UTC),
            bars=asset1_bars,
            root=tmp_path,
        )
    assert p2 is not None and ref_px <= p2 <= 1.5 * ref_px
    assert len(_ARTIFACT_CACHE) == 1
    assert dir_v2 in _ARTIFACT_CACHE
    assert dir_v1 not in _ARTIFACT_CACHE
    _ARTIFACT_CACHE.clear()


def test_pre_wave4_artifact_rejected_and_falls_back_to_q70(tmp_path: Path):
    """Pre-Wave-4 checkpoints without arch_version>=2 or target_mode raise and fallback."""
    import json

    from qt.models.market_transformer.job import load_artifacts

    settings = load_settings(profile="dev")
    mt_cfg = _wave4_tiny_cfg(lookback_bars=8, target_mode="favorable", aux_side_weight=0.0)
    model = MarketTransformer(bar_dim=BAR_DIM, ctx_dim=CTX_DIM, cfg=mt_cfg, dropout=0.0)
    scaler = BarContextScaler.fit(
        np.zeros((4, mt_cfg.lookback_bars, BAR_DIM), dtype=np.float32),
        np.zeros((4, CTX_DIM), dtype=np.float32),
    )

    art_dir = tmp_path / "market_transformer" / "1"
    save_artifacts(art_dir, model.state_dict(), scaler, mt_cfg)
    cfg_path = art_dir / "config.json"
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["arch_version"] == 2
    assert saved["target_mode"] == "favorable"

    # Simulate a pre-Wave-4 config.json (no arch_version, no target_mode).
    legacy_mt = dict(saved["market_transformer"])
    legacy_mt.pop("target_mode", None)
    legacy_payload = {
        "bar_dim": BAR_DIM,
        "ctx_dim": CTX_DIM,
        "market_transformer": legacy_mt,
    }
    cfg_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    with pytest.raises(ValueError, match="pre-Wave-4"):
        load_artifacts(art_dir)

    _ARTIFACT_CACHE.clear()
    df = _synthetic_bars(n_days=20, asset_ids=(1,))
    with patch(
        "qt.models.market_transformer.job.registry.active",
        return_value=("market_transformer", 1),
    ):
        px = limit_price_for_order(
            object(),
            settings,
            asset_id=1,
            side="buy",
            ref_price=100.0,
            asof=datetime(2024, 2, 1, 20, 0, tzinfo=UTC),
            bars=df,
            root=tmp_path,
        )
    assert px is None
    _ARTIFACT_CACHE.clear()


def test_fit_walk_forward_rejects_target_mode_mismatch():
    """fit_walk_forward must fail fast if data.target_mode != config target_mode."""
    from qt.models.market_transformer.job import fit_walk_forward

    settings = load_settings(profile="dev")
    holdout = settings.config.validation.holdout
    cfg_mode = str(settings.config.models.market_transformer.target_mode)
    wrong_mode = "signed" if cfg_mode == "favorable" else "favorable"

    df = _synthetic_bars(n_days=30, start="2020-01-02", asset_ids=(1,))
    data = build_samples_from_bars(
        df,
        lookback_bars=settings.config.models.market_transformer.lookback_bars,
        holdout=holdout,
        target_mode=wrong_mode,
    )
    with pytest.raises(ValueError, match="target_mode"):
        fit_walk_forward(data, settings, device="cpu", max_epochs=1, batch_size=8)
