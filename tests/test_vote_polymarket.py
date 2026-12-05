"""Tests for Phase 9d Polymarket vote model (dataset, MLP, history gate, streaming train)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from qt.common.config import VotePolymarketCfg, load
from qt.features.polymarket import BUCKET_FEATURE_SUFFIXES, build_bucket_features, feature_names
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import StreamingScaler, train_streaming_one
from qt.models.votes.data import VotePanel
from qt.models.votes.polymarket import (
    DAYS_PER_MONTH,
    PolymarketVoteDataset,
    VotePolymarket,
    check_polymarket_history_months,
)


def _make_panel(
    n_days: int = 30,
    n_assets: int = 3,
    n_af: int = 2,
    n_mf: int = 4,
    seed: int = 0,
) -> tuple[VotePanel, list[datetime]]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2025, 1, 1, 23, 0, tzinfo=UTC)
    dates_dt = [t0 + timedelta(days=i) for i in range(n_days)]
    dates_np = (
        pd.DatetimeIndex(dates_dt)
        .as_unit("ns")
        .tz_localize(None)
        .to_numpy()
    )
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_assets, n_af)).astype(np.float32)
    adj_asset = (raw_asset + 0.1).astype(np.float32)
    raw_market = rng.normal(0.0, 1.0, size=(n_days, n_mf)).astype(np.float32)
    adj_market = (raw_market - 0.1).astype(np.float32)
    news_meta = np.zeros((n_days, n_assets, 3), dtype=np.float32)

    panel = VotePanel(
        dates=dates_np,
        asset_ids=np.arange(1, n_assets + 1, dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_af)],
        market_features=[f"mf_{i}" for i in range(n_mf)],
        feature_families={f"af_{i}": "returns" for i in range(n_af)},
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
    )
    return panel, dates_dt


def test_dataset_concatenated_dimensions_layout_and_validation() -> None:
    panel, _ = _make_panel(n_days=12, n_assets=3, n_af=2, n_mf=4, seed=1)
    n_buckets = 4
    f_poly = n_buckets * len(BUCKET_FEATURE_SUFFIXES)
    poly = np.arange(12 * f_poly, dtype=np.float64).reshape(12, f_poly)

    day_indices = [4, 4, 8, 9]
    markets = ["equity", "crypto", "equity", "crypto"]
    ds = PolymarketVoteDataset(panel, poly, day_indices, markets, window_days=5)

    expected_poly_dim = 5 * f_poly
    expected_numeric_dim = 5 * (2 * 3 * 2 + 2 * 4 + 3 * 3) + 1
    assert ds.poly_dim == expected_poly_dim
    assert ds.numeric_dim == expected_numeric_dim
    assert ds.in_dim == ds.poly_dim + ds.numeric_dim
    assert len(ds) == 4

    batch = ds.get_batch(np.array([0, 1]))
    assert isinstance(batch, torch.Tensor)
    assert batch.device.type == "cpu"
    assert batch.dtype == torch.float32
    assert batch.shape == (2, ds.in_dim)

    # First slice is poly_features window [0..4] flattened
    np.testing.assert_allclose(
        batch[0, : ds.poly_dim].numpy(), poly[0:5].astype(np.float32).ravel()
    )
    # Last element is market flag (0.0 for equity, 1.0 for crypto)
    assert batch[0, -1].item() == 0.0
    assert batch[1, -1].item() == 1.0
    # Same day_idx -> identical features except market flag
    torch.testing.assert_close(batch[0, :-1], batch[1, :-1])

    # Empty batch works cleanly
    empty = ds.get_batch(np.array([], dtype=np.int64))
    assert empty.shape == (0, ds.in_dim)

    # Validation checks
    with pytest.raises(ValueError, match="poly_features.shape"):
        PolymarketVoteDataset(panel, poly[:10], day_indices, markets)

    with pytest.raises(ValueError, match="unknown market"):
        PolymarketVoteDataset(panel, poly, [5], ["bonds"])

    with pytest.raises(ValueError, match="out of bounds"):
        PolymarketVoteDataset(panel, poly, [12], ["equity"])


def test_zero_leakage_unavailable_bucket_and_streaming_scaler() -> None:
    panel, dates_dt = _make_panel(n_days=20, n_assets=2, n_af=2, n_mf=2, seed=2)
    buckets = ("elections", "fed_policy")

    # fed_policy only becomes available on day 12; elections is never available
    markets_df = pd.DataFrame(
        [
            {
                "market_id": "m_fed",
                "bucket": "fed_policy",
                "yes_token_id": "tok_fed",
                "created_at": dates_dt[12],
                "end_date": dates_dt[19] + timedelta(days=30),
                "resolved_at": pd.NaT,
                "volume_usd": 250_000.0,
            }
        ]
    )
    ticks_df = pd.DataFrame(
        [
            {
                "yes_token_id": "tok_fed",
                "ts": dates_dt[i],
                "prob": 0.40 + 0.02 * (i - 12),
                "released_at": dates_dt[i],
            }
            for i in range(12, 20)
        ]
    )
    poly_df = build_bucket_features(markets_df, ticks_df, dates_dt, buckets)
    assert list(poly_df.columns) == feature_names(buckets)
    poly_arr = poly_df.to_numpy(dtype=np.float32)

    # Verify unavailable days have prob=NaN, dp_*=0, log_vol=0, available=0
    assert np.isnan(poly_df["poly_elections_prob"]).all()
    assert (poly_df["poly_elections_available"] == 0.0).all()
    assert np.isnan(poly_df["poly_fed_policy_prob"].iloc[:12]).all()
    assert (poly_df["poly_fed_policy_dp_1d"].iloc[:12] == 0.0).all()
    assert (poly_df["poly_fed_policy_log_vol"].iloc[:12] == 0.0).all()
    assert (poly_df["poly_fed_policy_available"].iloc[:12] == 0.0).all()

    day_indices = np.arange(5, 20, dtype=np.int64)
    mkts = ["equity" if i % 2 == 0 else "crypto" for i in range(len(day_indices))]
    ds = PolymarketVoteDataset(panel, poly_arr, day_indices, mkts, window_days=5)

    # Sample at day 10 (index 5) preserves NaNs for unavailable prob and sees zero future data
    b_early = ds.get_batch(np.array([5]))
    assert torch.isnan(b_early[:, : ds.poly_dim]).any()

    # Leak check: corrupt all future poly rows (> day 10) -> day 10 batch is bit-identical
    poly_corrupt = poly_arr.copy()
    poly_corrupt[11:] = 9999.0
    ds_corrupt = PolymarketVoteDataset(panel, poly_corrupt, day_indices, mkts, window_days=5)
    b_early_corrupt = ds_corrupt.get_batch(np.array([5]))
    torch.testing.assert_close(b_early, b_early_corrupt, equal_nan=True)

    # StreamingScaler fit on early fold (days 5..15) produces finite zero-centered outputs
    fit_idx = np.arange(0, 11, dtype=np.int64)
    scaler = StreamingScaler.fit_batches(ds, fit_idx, batch_size=4)
    assert np.isfinite(scaler.mean).all()
    assert np.isfinite(scaler.std).all()

    transformed = scaler.transform_tensor(ds.get_batch(np.arange(len(ds))))
    assert torch.isfinite(transformed).all()
    # Unavailable elections prob column is all-NaN -> mean=0, std=1 -> mapped cleanly to 0.0
    elections_prob_col = 0
    assert torch.all(transformed[:, elections_prob_col] == 0.0)

    # Scaler leak check: corrupting rows outside fit_idx leaves scaler unchanged
    poly_future_corrupt = poly_arr.copy()
    poly_future_corrupt[16:] = -7777.0
    ds_fc = PolymarketVoteDataset(panel, poly_future_corrupt, day_indices, mkts, window_days=5)
    scaler2 = StreamingScaler.fit_batches(ds_fc, fit_idx, batch_size=4)
    np.testing.assert_array_equal(scaler.mean, scaler2.mean)
    np.testing.assert_array_equal(scaler.std, scaler2.std)


def test_architecture_parity_with_9a_mlp_and_init() -> None:
    cfg = load().config.models.votes.polymarket
    assert cfg.hidden == 256
    assert cfg.layers == 6
    assert cfg.activation == "tanh"
    assert cfg.init == "xavier_normal"
    assert cfg.skip_connections is False

    torch.manual_seed(123)
    in_dim = 128
    model = VotePolymarket(in_dim=in_dim, cfg=cfg, dropout=0.1)

    # Input projection: Linear(in_dim, 256) -> LayerNorm(256) -> Tanh -> Dropout(0.1)
    assert isinstance(model.input_proj[0], nn.Linear)
    assert model.input_proj[0].in_features == in_dim
    assert model.input_proj[0].out_features == 256
    assert isinstance(model.input_proj[1], nn.LayerNorm)
    assert isinstance(model.input_proj[2], nn.Tanh)
    assert isinstance(model.input_proj[3], nn.Dropout)

    # 6 hidden blocks: Linear(256, 256) -> LayerNorm(256) -> Tanh -> Dropout(0.1)
    assert len(model.blocks) == 6
    for block in model.blocks:
        assert isinstance(block[0], nn.Linear)
        assert block[0].in_features == 256 and block[0].out_features == 256
        assert isinstance(block[1], nn.LayerNorm)
        assert isinstance(block[2], nn.Tanh)
        assert isinstance(block[3], nn.Dropout)

    # Output head: Linear(256, 3)
    assert isinstance(model.head, nn.Linear)
    assert model.head.in_features == 256 and model.head.out_features == 3
    assert model.skip_connections is False

    # Xavier-normal init check: biases zero, weight std near gain * sqrt(2 / (fan_in + fan_out))
    gain_tanh = nn.init.calculate_gain("tanh")
    expected_hidden_std = gain_tanh * math.sqrt(2.0 / (256 + 256))
    hidden_weights = torch.cat([b[0].weight.detach().reshape(-1) for b in model.blocks])
    assert abs(float(hidden_weights.std()) - expected_hidden_std) < 0.015
    assert torch.all(model.input_proj[0].bias == 0.0)
    assert torch.all(model.head.bias == 0.0)
    for b in model.blocks:
        assert torch.all(b[0].bias == 0.0)

    # Verify no skip connections when skip_connections=False vs True
    model.eval()
    x = torch.randn(4, in_dim)
    with torch.no_grad():
        y_no_skip = model(x)
    assert y_no_skip.shape == (4, 3)

    cfg_skip = cfg.model_copy(update={"skip_connections": True})
    model_skip = VotePolymarket(in_dim=in_dim, cfg=cfg_skip, dropout=0.1)
    model_skip.load_state_dict(model.state_dict())
    model_skip.eval()
    with torch.no_grad():
        y_skip = model_skip(x)
    assert not torch.allclose(y_no_skip, y_skip)

    # Verify kaiming_normal init support
    cfg_kaiming = VotePolymarketCfg(
        window_days=5,
        hidden=64,
        layers=2,
        activation="gelu",
        init="kaiming_normal",
        skip_connections=False,
        min_months=6,
        micro_batch=8,
    )
    m_k = VotePolymarket(in_dim=32, cfg=cfg_kaiming, dropout=0.0)
    assert m_k(torch.randn(3, 32)).shape == (3, 3)
    assert torch.all(m_k.head.bias == 0.0)


def test_check_polymarket_history_months() -> None:
    t0 = datetime(2025, 1, 1, 23, 0, tzinfo=UTC)

    # Empty
    ok, span = check_polymarket_history_months([], np.array([], dtype=bool))
    assert (ok, span) == (False, 0.0)

    # Single available day -> fewer than 2 available dates
    dates_10 = [t0 + timedelta(days=i) for i in range(10)]
    mask_one = np.zeros(10, dtype=np.float32)
    mask_one[4] = 1.0
    ok, span = check_polymarket_history_months(dates_10, mask_one)
    assert (ok, span) == (False, 0.0)

    # Short span (< 6 months): 90 days
    dates_90 = [t0 + timedelta(days=i) for i in range(91)]
    mask_90 = np.ones(91, dtype=bool)
    ok, span = check_polymarket_history_months(dates_90, mask_90, min_months=6.0)
    assert ok is False
    assert math.isclose(span, 90.0 / DAYS_PER_MONTH, rel_tol=1e-9)

    # >= 6 months: 200 days
    dates_200 = [t0 + timedelta(days=i) for i in range(201)]
    mask_200 = np.ones(201, dtype=np.float32)
    ok, span = check_polymarket_history_months(dates_200, mask_200, min_months=6.0)
    assert ok is True
    assert math.isclose(span, 200.0 / DAYS_PER_MONTH, rel_tol=1e-9)

    # 2D (T, B) mask with staggered buckets: bucket 0 on day 10, bucket 1 on day 200 -> 190d >= 6m
    mask_2d = np.zeros((201, 4), dtype=np.float32)
    mask_2d[10, 0] = 1.0
    mask_2d[200, 1] = 1.0
    ok, span = check_polymarket_history_months(dates_200, mask_2d, min_months=6.0)
    assert ok is True
    assert math.isclose(span, 190.0 / DAYS_PER_MONTH, rel_tol=1e-9)

    # Validation errors
    with pytest.raises(ValueError, match="dates length"):
        check_polymarket_history_months(dates_10, np.ones(5))
    with pytest.raises(ValueError, match="1D or 2D"):
        check_polymarket_history_months(dates_10, np.ones((10, 2, 2)))


@pytest.mark.parametrize(
    "device_str",
    ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []),
)
def test_end_to_end_train_streaming_one(device_str: str) -> None:
    rng = np.random.default_rng(77)
    n_days = 60
    panel, _ = _make_panel(n_days=n_days, n_assets=2, n_af=2, n_mf=2, seed=77)
    f_poly = 2 * len(BUCKET_FEATURE_SUFFIXES)
    poly = rng.normal(0.0, 1.0, size=(n_days, f_poly)).astype(np.float32)
    # Inject realistic NaNs for an unavailable bucket on early days
    poly[:15, 0] = np.nan

    day_indices = np.repeat(np.arange(5, n_days, dtype=np.int64), 2)
    markets = ["equity", "crypto"] * (n_days - 5)
    n_samples = len(day_indices)

    ds = PolymarketVoteDataset(panel, poly, day_indices, markets, window_days=5)
    # Construct a learnable target from poly feature + market flag
    signal = poly[day_indices, 1] + np.where(np.array(markets) == "crypto", 0.3, -0.3)
    y = np.where(signal > 0.35, 1, np.where(signal < -0.35, -1, 0)).astype(np.int64)

    inner = Inner(
        fit=np.arange(0, 70, dtype=np.int64),
        val=np.arange(70, 90, dtype=np.int64),
        cal=np.arange(90, n_samples, dtype=np.int64),
    )

    settings = load()
    ms = settings.config.models.for_slot("polymarket").model_copy(
        update={"max_epochs": 4, "patience": 3, "lr": 5e-3}
    )
    poly_cfg = settings.config.models.votes.polymarket.model_copy(
        update={"hidden": 32, "layers": 2}
    )
    use_cuda = device_str.startswith("cuda")
    plan = DevicePlan(
        device=device_str,
        autocast="bfloat16" if use_cuda else None,
        fused_adamw=use_cuda,
        compile=False,
    )

    fitted = train_streaming_one(
        lambda: VotePolymarket(ds.in_dim, poly_cfg, dropout=ms.dropout),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=16,
    )
    assert len(fitted.history) >= 1
    assert all(math.isfinite(v) for v in fitted.history)
    assert fitted.scaler is not None

    probs = fitted.predict_for(ds, inner.cal, batch_size=16)
    assert probs.shape == (len(inner.cal), 3)
    assert np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
