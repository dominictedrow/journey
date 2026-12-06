"""Unit tests for Phase 9a CNN #1 vote model & streaming dataset (D-083)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn1Cfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import train_streaming_one
from qt.models.votes.cnn1 import (
    Cnn1VoteDataset,
    SpatialLayerNorm2d,
    SpatialPyramidPool2d,
    VoteCnn1,
    compute_correlation_row_order,
)
from qt.models.votes.data import VotePanel


def _make_panel(
    n_days: int = 80,
    n_assets: int = 3,
    *,
    seed: int = 7,
) -> VotePanel:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B").to_numpy(dtype="datetime64[ns]")
    asset_ids = np.arange(1, n_assets + 1, dtype=np.int64)
    asset_features = ["vol_20d", "ret_1d", "trend_sma", "ret_5d"]
    market_features = ["mkt_vix", "mkt_ret_1d"]
    feature_families = {
        "vol_20d": "volatility",
        "ret_1d": "returns",
        "trend_sma": "trend",
        "ret_5d": "returns",
        "mkt_vix": "volatility",
        "mkt_ret_1d": "returns",
    }
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_assets, len(asset_features))).astype(
        np.float32
    )
    adj_asset = raw_asset.copy()
    adj_asset[10:15, 0, 1] = np.nan
    adj_asset[60:64, n_assets - 1, 0] = np.nan

    raw_market = rng.normal(0.0, 1.0, size=(n_days, len(market_features))).astype(np.float32)
    adj_market = raw_market.copy()
    if n_days > 62:
        adj_market[62, 0] = np.nan

    news_meta = np.zeros((n_days, n_assets, 3), dtype=np.float32)
    news_meta[:, :, 0] = rng.normal(0.0, 0.2, size=(n_days, n_assets)).astype(np.float32)
    news_meta[50:, :, 2] = 1.0

    return VotePanel(
        dates=dates,
        asset_ids=asset_ids,
        asset_features=asset_features,
        market_features=market_features,
        feature_families=feature_families,
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
    )


def _make_cfg(**overrides: object) -> VoteCnn1Cfg:
    base: dict[str, object] = {
        "window_days": 64,
        "channels": [32, 64, 128, 256],
        "kernel": 3,
        "pool": 2,
        "activation": "gelu",
        "init": "xavier_normal",
        "spp_levels": [1, 2, 4],
        "use_spp": True,
        "row_order": "family",
        "conv_dim": 2,
        "micro_batch": 8,
    }
    base.update(overrides)
    return VoteCnn1Cfg(**base)  # type: ignore[arg-type]


def _tiny_model_settings() -> ModelSettings:
    return ModelSettings(
        kind="vote",
        lr=1e-3,
        weight_decay=1e-2,
        grad_clip=1.0,
        dropout=0.1,
        max_epochs=2,
        patience=2,
        min_delta=1e-6,
        val_frac=0.15,
        cal_frac=0.10,
        batch_size=4,
        accum_steps=1,
        seeds=1,
        calibration="temperature",
        augmentation=AugmentCfg(bootstrap=False, mixup=False, mean_block=5, mixup_alpha=0.2),
        gpu=None,
        split="none",
        split_ratio=[1, 1],
        compile="off",
        checkpointing=False,
        fused_ce=False,
    )


def test_cnn1_dataset_tensor_layout_channels_and_left_pad() -> None:
    panel = _make_panel(n_days=80, n_assets=3)
    # Include an early day (day_idx=10 < 64) to verify left-padding NaNs + mask
    day_indices = np.array([10, 65, 70], dtype=np.int64)
    markets = ["equity", "crypto", "equity"]
    ds = Cnn1VoteDataset(panel, day_indices, markets, window_days=64, row_order="family")

    expected_rows = (
        panel.n_assets * panel.n_asset_features + panel.n_market_features + panel.n_assets * 3
    )
    assert ds.n_rows == expected_rows
    assert len(ds) == 3

    batch = ds.get_batch(np.array([0, 1, 2]))
    assert isinstance(batch, torch.Tensor)
    assert batch.dtype == torch.float32
    assert batch.shape == (3, 3, expected_rows, 64)

    # Channel 0: no NaNs anywhere (NaN -> 0.0)
    assert torch.isfinite(batch).all()
    # Channel 1: strictly binary {0.0, 1.0}
    mask = batch[:, 1]
    assert torch.all((mask == 0.0) | (mask == 1.0))
    # Where mask == 0, channel 0 must be exactly 0.0
    assert torch.all(batch[:, 0][mask == 0.0] == 0.0)

    # Sample 0 has day_idx=10 -> first (64 - 11) = 53 columns are left-padded NaNs
    assert torch.all(batch[0, 1, :, :53] == 0.0)
    assert torch.all(batch[0, 0, :, :53] == 0.0)
    # Last 11 columns have valid finite entries
    assert float(batch[0, 1, :, 53:].mean()) > 0.5

    # Sample 1 (day_idx=65) includes injected NaN at adj_market[62, 0] (window col 60)
    mkt_vix_row = next(i for i, (_, name, _) in enumerate(ds.row_specs) if name == "mkt_vix")
    assert batch[1, 1, mkt_vix_row, 60] == 0.0
    assert batch[1, 0, mkt_vix_row, 60] == 0.0
    assert batch[1, 1, mkt_vix_row, 61] == 1.0

    # Channel 2: constant market flag (0.0 for equity, 1.0 for crypto)
    assert torch.all(batch[0, 2] == 0.0)
    assert torch.all(batch[1, 2] == 1.0)
    assert torch.all(batch[2, 2] == 0.0)


def test_family_row_ordering_groups_by_feature_families() -> None:
    panel = _make_panel(n_days=70, n_assets=3)
    ds = Cnn1VoteDataset(panel, [65], ["equity"], window_days=64, row_order="family")

    families = [fam for fam, _, _ in ds.row_specs]
    # All occurrences of each family must form one contiguous vertical block
    seen: set[str] = set()
    prev: str | None = None
    for fam in families:
        if fam != prev:
            assert fam not in seen, f"family {fam!r} is split across non-adjacent rows: {families}"
            seen.add(fam)
            prev = fam

    # Within each family, specs are sorted by (family, feature_name, asset_idx)
    assert ds.row_specs == sorted(ds.row_specs)


def test_correlation_row_order_is_train_fold_only_and_clusters() -> None:
    panel = _make_panel(n_days=80, n_assets=2, seed=42)
    # Create two strongly correlated asset features on days 0..49
    t = np.linspace(0.0, 4.0 * np.pi, 50, dtype=np.float32)
    panel.adj_asset[:50, 0, 0] = np.sin(t)
    panel.adj_asset[:50, 1, 3] = np.sin(t) + 0.01

    train_days = np.arange(0, 50, dtype=np.int64)
    perm_before = compute_correlation_row_order(panel, train_days)
    n_rows = panel.n_assets * panel.n_asset_features + panel.n_market_features + panel.n_assets * 3
    assert perm_before.shape == (n_rows,)
    assert np.array_equal(np.sort(perm_before), np.arange(n_rows, dtype=np.int64))
    # Strongly correlated rows (asset 0 feat 0 -> idx 0, asset 1 feat 3 -> idx 7) cluster adjacent
    pos0 = int(np.where(perm_before == 0)[0][0])
    pos7 = int(np.where(perm_before == 7)[0][0])
    assert abs(pos0 - pos7) == 1

    # Mutate future days (50..79) drastically — train-fold permutation must not change!
    panel.adj_asset[50:, :, :] = 999.0
    panel.adj_market[50:, :] = -999.0
    panel.news_meta[50:, :, :] = 42.0
    perm_after = compute_correlation_row_order(panel, train_days)
    assert np.array_equal(perm_before, perm_after)

    # Verify dataset accepts custom_row_perm and rejects malformed permutations
    ds_corr = Cnn1VoteDataset(
        panel,
        [65],
        ["equity"],
        window_days=64,
        row_order="correlation",
        custom_row_perm=perm_before,
    )
    assert np.array_equal(ds_corr.row_perm, perm_before)

    with pytest.raises(ValueError, match="custom_row_perm"):
        Cnn1VoteDataset(
            panel,
            [65],
            ["equity"],
            window_days=64,
            row_order="correlation",
            custom_row_perm=np.array([0, 1, 2], dtype=np.int64),
        )

    # Fallback when custom_row_perm is None is deterministic
    ds_fallback = Cnn1VoteDataset(panel, [65], ["equity"], window_days=64, row_order="correlation")
    assert ds_fallback.n_rows == n_rows


def test_correlation_row_order_large_h_feature_level_path() -> None:
    panel = _make_panel(n_days=80, n_assets=3, seed=99)
    train_days = np.arange(0, 50, dtype=np.int64)
    n_rows = (
        panel.n_assets * panel.n_asset_features + panel.n_market_features + panel.n_assets * 3
    )
    # Force the memory-safe large-H feature-level clustering path via max_exact_rows=4
    perm_before = compute_correlation_row_order(panel, train_days, max_exact_rows=4)
    assert perm_before.shape == (n_rows,)
    assert np.array_equal(np.sort(perm_before), np.arange(n_rows, dtype=np.int64))

    # Future mutation outside train_days must not affect the permutation
    panel.adj_asset[50:, :, :] = 777.0
    panel.adj_market[50:, :] = -777.0
    panel.news_meta[50:, :, :] = 12.0
    perm_after = compute_correlation_row_order(panel, train_days, max_exact_rows=4)
    assert np.array_equal(perm_before, perm_after)


def test_day_indices_bounds_validation() -> None:
    panel = _make_panel(n_days=30, n_assets=2)
    with pytest.raises(ValueError, match="out of bounds"):
        Cnn1VoteDataset(panel, [-1, 5], ["equity", "crypto"], window_days=16)
    with pytest.raises(ValueError, match="out of bounds"):
        Cnn1VoteDataset(panel, [5, 30], ["equity", "crypto"], window_days=16)
    with pytest.raises(ValueError, match="out of bounds"):
        compute_correlation_row_order(panel, [0, 30])


def test_return_dict_mode_scales_channel0_only_and_preserves_mask_and_flag() -> None:
    panel = _make_panel(n_days=75, n_assets=2, seed=21)
    # Scale channel 0 values up so standardization has a clear non-trivial mean/std
    panel.adj_asset[:] = panel.adj_asset * 10.0 + 50.0
    day_indices = np.arange(55, 75, dtype=np.int64)
    markets = ["equity" if i % 2 == 0 else "crypto" for i in range(len(day_indices))]
    y = np.array([-1, 0, 1] * 7, dtype=np.int64)[: len(day_indices)]

    ds = Cnn1VoteDataset(
        panel, day_indices, markets, window_days=64, row_order="family", return_dict=True
    )
    batch = ds.get_batch(np.array([0, 1, 5]))
    assert isinstance(batch, dict)
    assert set(batch.keys()) == {"x", "mask", "market_flag"}
    assert batch["x"].shape == (3, 1, ds.n_rows, 64)
    assert batch["mask"].shape == (3, 1, ds.n_rows, 64)
    assert batch["market_flag"].shape == (3, 1, ds.n_rows, 64)
    # Raw NaNs preserved in x so StreamingScaler ignores them when computing mean/std
    assert torch.isnan(batch["x"]).any()
    assert torch.all((batch["mask"] == 0.0) | (batch["mask"] == 1.0))
    assert torch.all(batch["market_flag"][0] == 0.0)
    assert torch.all(batch["market_flag"][1] == 1.0)

    cfg = _make_cfg(channels=[8, 16, 16, 32], use_spp=True, spp_levels=[1, 2])
    ms = _tiny_model_settings()
    inner = Inner(
        fit=np.arange(0, 12, dtype=np.int64),
        val=np.arange(12, 16, dtype=np.int64),
        cal=np.arange(16, 20, dtype=np.int64),
    )
    plan = DevicePlan(device="cpu", autocast=None, compile=False, fused_adamw=False)

    fitted = train_streaming_one(
        lambda: VoteCnn1(in_channels=3, cfg=cfg, dropout=ms.dropout),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=4,
        use_scaler=True,
    )
    assert fitted.scaler is not None
    # Scaler fits ONLY channel 0: shape (1, H, W), NOT (3, H, W)
    assert fitted.scaler.mean.shape == (1, ds.n_rows, 64)
    assert fitted.scaler.std.shape == (1, ds.n_rows, 64)

    # Verify scaled x is finite and mask/market_flag remain exact 0/1
    scaled_x = fitted.scaler.transform_tensor(batch["x"])
    assert torch.isfinite(scaled_x).all()
    assert torch.all((batch["mask"] == 0.0) | (batch["mask"] == 1.0))
    assert torch.all((batch["market_flag"] == 0.0) | (batch["market_flag"] == 1.0))

    probs = fitted.predict_for(ds, inner.cal, batch_size=4)
    assert probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_spatial_pyramid_pool2d_and_spp_vs_global_pooling() -> None:
    spp = SpatialPyramidPool2d(levels=(1, 2, 4))
    assert spp.out_multiplier == 1 + 4 + 16
    x_feat = torch.randn(2, 16, 7, 9)
    out = spp(x_feat)
    assert out.shape == (2, 16 * 21)

    # VoteCnn1 with use_spp=True vs use_spp=False (EXP-013)
    cfg_spp = _make_cfg(channels=[8, 16, 32, 64], use_spp=True, spp_levels=[1, 2, 4])
    cfg_glob = _make_cfg(channels=[8, 16, 32, 64], use_spp=False)
    m_spp = VoteCnn1(in_channels=3, cfg=cfg_spp, dropout=0.1)
    m_glob = VoteCnn1(in_channels=3, cfg=cfg_glob, dropout=0.1)

    assert m_spp.pooled_dim == 64 * 21
    assert m_glob.pooled_dim == 64 * 2
    # Classifier head hidden dim tracks cfg.channels[-1] (64 here, 256 in default config)
    first_head_linear = m_spp.head[0]
    assert isinstance(first_head_linear, nn.Linear)
    assert first_head_linear.out_features == 64

    x = torch.randn(4, 3, 20, 64)
    y_spp = m_spp(x)
    y_glob = m_glob(x)
    assert y_spp.shape == (4, 3)
    assert y_glob.shape == (4, 3)
    y_spp.sum().backward()
    y_glob.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_spp.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_glob.parameters())


def test_conv_dim_2_vs_1_and_small_spatial_dims() -> None:
    for conv_dim in (2, 1):
        cfg = _make_cfg(channels=[8, 16, 32, 64], conv_dim=conv_dim, use_spp=True)
        model = VoteCnn1(in_channels=3, cfg=cfg, dropout=0.1)
        # Standard 64-day window
        x = torch.randn(3, 3, 12, 64)
        logits = model(x)
        assert logits.shape == (3, 3)
        logits.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

        # Very small synthetic spatial input (H=2, W=4) must not crash pooling
        model.zero_grad()
        x_small = torch.randn(2, 3, 2, 4)
        logits_small = model(x_small)
        assert logits_small.shape == (2, 3)
        logits_small.sum().backward()


def test_spatial_layer_norm_2d_3d_and_4d() -> None:
    ln = SpatialLayerNorm2d(16)
    x4 = torch.randn(2, 16, 5, 8)
    y4 = ln(x4)
    assert y4.shape == x4.shape
    # GroupNorm(1, C) = native NCHW LayerNorm over (C, H, W) per sample (D-089)
    assert torch.allclose(y4.mean(dim=(1, 2, 3)), torch.zeros(2), atol=1e-5)

    x3 = torch.randn(4, 16, 12)
    y3 = ln(x3)
    assert y3.shape == x3.shape
    assert torch.allclose(y3.mean(dim=(1, 2)), torch.zeros(4), atol=1e-5)


def test_xavier_and_kaiming_initialization() -> None:
    for init_name in ("xavier_normal", "kaiming_normal"):
        cfg = _make_cfg(channels=[8, 16, 32, 64], init=init_name)
        model = VoteCnn1(in_channels=3, cfg=cfg, dropout=0.1)
        conv_or_lin = [
            m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear))
        ]
        assert len(conv_or_lin) == 4 + 2  # 4 conv blocks + 2 head linear layers
        for mod in conv_or_lin:
            assert torch.isfinite(mod.weight).all()
            assert float(mod.weight.detach().std()) > 0.0
            if mod.bias is not None:
                assert torch.all(mod.bias == 0.0)


@pytest.mark.parametrize("use_scaler", [False, True])
def test_train_streaming_one_end_to_end_cpu(use_scaler: bool) -> None:
    panel = _make_panel(n_days=75, n_assets=2, seed=11)
    # 20 samples alternating equity/crypto
    day_indices = np.arange(55, 75, dtype=np.int64)
    markets = ["equity" if i % 2 == 0 else "crypto" for i in range(len(day_indices))]
    y = np.array([-1, 0, 1] * 7, dtype=np.int64)[: len(day_indices)]

    ds = Cnn1VoteDataset(panel, day_indices, markets, window_days=64, row_order="family")
    cfg = _make_cfg(channels=[8, 16, 16, 32], use_spp=True, spp_levels=[1, 2])
    ms = _tiny_model_settings()
    inner = Inner(
        fit=np.arange(0, 12, dtype=np.int64),
        val=np.arange(12, 16, dtype=np.int64),
        cal=np.arange(16, 20, dtype=np.int64),
    )
    plan = DevicePlan(device="cpu", autocast=None, compile=False, fused_adamw=False)

    fitted = train_streaming_one(
        lambda: VoteCnn1(in_channels=3, cfg=cfg, dropout=ms.dropout),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=4,
        use_scaler=use_scaler,
    )
    assert len(fitted.history) >= 1
    assert np.isfinite(fitted.temperature) and fitted.temperature > 0.0

    probs = fitted.predict_for(ds, inner.cal, batch_size=4)
    assert probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.gpu
def test_train_streaming_one_end_to_end_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    panel = _make_panel(n_days=75, n_assets=2, seed=13)
    day_indices = np.arange(55, 75, dtype=np.int64)
    markets = ["equity" if i % 2 == 0 else "crypto" for i in range(len(day_indices))]
    y = np.array([-1, 0, 1] * 7, dtype=np.int64)[: len(day_indices)]

    ds = Cnn1VoteDataset(panel, day_indices, markets, window_days=64, row_order="family")
    cfg = _make_cfg(channels=[8, 16, 16, 32], use_spp=True, spp_levels=[1, 2])
    ms = _tiny_model_settings()
    inner = Inner(
        fit=np.arange(0, 12, dtype=np.int64),
        val=np.arange(12, 16, dtype=np.int64),
        cal=np.arange(16, 20, dtype=np.int64),
    )
    plan = DevicePlan(device="cuda:0", autocast="bfloat16", compile=False, fused_adamw=True)

    fitted = train_streaming_one(
        lambda: VoteCnn1(in_channels=3, cfg=cfg, dropout=ms.dropout),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=4,
        use_scaler=False,
    )
    probs = fitted.predict_for(ds, inner.cal, batch_size=4)
    assert probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
