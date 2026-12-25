"""Tests for per-market split 2-channel vote_cnn1 (separate equity/crypto models)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
import torch

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn1Cfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import StreamingScaler, _apply_scaler, _forward_model
from qt.models.votes.cnn1 import (
    Cnn1VoteDataset,
    VoteCnn1,
    active_market_row_indices,
    build_market_cross_section_tables,
    train_cnn1_one,
    train_cnn1_seeds,
)
from qt.models.votes.data import VotePanel


def _tiny_ms(**overrides: Any) -> ModelSettings:
    base: dict[str, Any] = {
        "kind": "vote",
        "lr": 5e-3,
        "weight_decay": 5e-2,
        "grad_clip": 1.0,
        "dropout": 0.1,
        "max_epochs": 4,
        "patience": 3,
        "min_delta": 0.0,
        "val_frac": 0.15,
        "cal_frac": 0.10,
        "batch_size": 8,
        "accum_steps": 1,
        "seeds": 2,
        "calibration": "temperature",
        "augmentation": AugmentCfg(bootstrap=False, mixup=False, mean_block=5, mixup_alpha=0.2),
        "gpu": None,
        "split": "none",
        "split_ratio": [1, 1],
        "compile": "off",
        "checkpointing": False,
        "fused_ce": False,
    }
    base.update(overrides)
    return ModelSettings(**base)


def _make_split_panel(
    n_days: int = 44,
    seed: int = 7,
) -> VotePanel:
    """Create a panel where equity and crypto have distinct NaN-only feature columns."""
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, 23, 0, tzinfo=UTC)
    dates = np.array(
        [
            np.datetime64((start + timedelta(days=i)).replace(tzinfo=None), "ns")
            for i in range(n_days)
        ],
        dtype="datetime64[ns]",
    )
    # 4 assets: 0,1 = equity; 2,3 = crypto; 3 asset features:
    # af_0: valid for both; af_1: equity-only (NaN for crypto); af_2: crypto-only (NaN for equity)
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, 4, 3)).astype(np.float32)
    raw_asset[:, 2:, 1] = np.nan
    raw_asset[:, :2, 2] = np.nan
    raw_market = rng.normal(0.0, 1.0, size=(n_days, 2)).astype(np.float32)
    news_meta = np.zeros((n_days, 4, 3), dtype=np.float32)
    return VotePanel(
        dates=dates,
        asset_ids=np.arange(1, 5, dtype=np.int64),
        asset_features=["af_both", "af_eq_only", "af_cr_only"],
        market_features=["mf_0", "mf_1"],
        feature_families={
            "af_both": "returns",
            "af_eq_only": "equity_only",
            "af_cr_only": "crypto_only",
        },
        raw_asset=raw_asset,
        adj_asset=raw_asset.copy(),
        raw_market=raw_market,
        adj_market=raw_market.copy(),
        news_meta=news_meta,
        asset_classes=["equity", "equity", "crypto", "crypto"],
    )


@pytest.mark.parametrize("row_mode", ["cross_section", "full"])
def test_dataset_include_market_flag_false_shapes_and_dict(row_mode: str) -> None:
    """include_market_flag=False emits 2-channel tensors or {x, mask} dicts without market_flag."""
    panel = _make_split_panel(n_days=24, seed=1)
    days = np.arange(8, 24, dtype=np.int64)
    mkts = ["equity"] * len(days)

    ds_dict = Cnn1VoteDataset(
        panel,
        days,
        mkts,
        window_days=8,
        row_mode=row_mode,
        return_dict=True,
        include_market_flag=False,
    )
    assert ds_dict.in_channels == 2
    batch_dict = ds_dict.get_batch(np.array([0, 1, 2]))
    assert isinstance(batch_dict, dict)
    assert set(batch_dict.keys()) == {"x", "mask"}
    assert batch_dict["x"].shape == (3, 1, ds_dict.n_rows, 8)
    assert batch_dict["mask"].shape == (3, 1, ds_dict.n_rows, 8)
    # NaNs stay intact in x (for StreamingScaler) and mask marks finite entries
    assert torch.equal(torch.isfinite(batch_dict["x"]), batch_dict["mask"] == 1.0)

    ds_tensor = Cnn1VoteDataset(
        panel,
        days,
        mkts,
        window_days=8,
        row_mode=row_mode,
        return_dict=False,
        include_market_flag=False,
    )
    assert ds_tensor.in_channels == 2
    batch_t = ds_tensor.get_batch(np.array([0, 1, 2]))
    assert isinstance(batch_t, torch.Tensor)
    assert batch_t.shape == (3, 2, ds_tensor.n_rows, 8)
    assert torch.isfinite(batch_t).all()
    assert torch.equal(batch_t[:, 1:2], batch_dict["mask"])


def test_active_market_row_indices_no_val_test_leakage_and_reduces_h() -> None:
    """active_market_row_indices drops rows that are all-NaN on train days even if finite later."""
    # Shape (T=30, H=5):
    # col 0: always finite
    # col 1: all-NaN on train [0..19], finite on val/test [20..29] -> MUST be dropped
    # col 2: all-NaN everywhere -> MUST be dropped
    # col 3: single finite value on day 5 -> MUST be kept
    # col 4: finite on train [0..19], NaN on val/test [20..29] -> MUST be kept
    table = np.full((30, 5), np.nan, dtype=np.float32)
    table[:, 0] = 1.0
    table[20:, 1] = 2.0
    table[5, 3] = 3.0
    table[:20, 4] = 4.0

    train_days = np.arange(0, 20, dtype=np.int64)
    active = active_market_row_indices(table, train_days)
    np.testing.assert_array_equal(active, np.array([0, 3, 4], dtype=np.int64))

    # Validation checks
    with pytest.raises(ValueError, match="2D"):
        active_market_row_indices(np.zeros((10,), dtype=np.float32), train_days)
    with pytest.raises(ValueError, match="non-empty"):
        active_market_row_indices(table, np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="out of bounds"):
        active_market_row_indices(table, np.array([0, 30], dtype=np.int64))


def test_dataset_active_row_mask_and_custom_perm_reduce_height() -> None:
    """Passing active_row_mask or active_market_row_indices reduces H cleanly for each market."""
    panel = _make_split_panel(n_days=30, seed=3)
    cs_tables = build_market_cross_section_tables(panel)
    eq_mat, eq_specs = cs_tables["equity"]
    cr_mat, cr_specs = cs_tables["crypto"]
    train_days = np.arange(0, 20, dtype=np.int64)

    eq_active = active_market_row_indices(eq_mat, train_days)
    cr_active = active_market_row_indices(cr_mat, train_days)
    # 5 stats for af_cr_only are all-NaN for equity; 5 stats for af_eq_only are all-NaN for crypto
    assert len(eq_active) == len(eq_specs) - 5
    assert len(cr_active) == len(cr_specs) - 5
    assert not np.array_equal(eq_active, cr_active)

    eq_mask = np.zeros(len(eq_specs), dtype=bool)
    eq_mask[eq_active] = True

    days = np.arange(10, 30, dtype=np.int64)
    ds_via_mask = Cnn1VoteDataset(
        panel,
        days,
        ["equity"] * len(days),
        window_days=8,
        row_mode="cross_section",
        cs_tables=cs_tables,
        return_dict=True,
        include_market_flag=False,
        active_row_mask=eq_mask,
    )
    ds_via_perm = Cnn1VoteDataset(
        panel,
        days,
        ["equity"] * len(days),
        window_days=8,
        row_mode="cross_section",
        cs_tables=cs_tables,
        custom_row_perm=eq_active,
        return_dict=True,
        include_market_flag=False,
    )
    assert ds_via_mask.n_rows == len(eq_active)
    assert ds_via_perm.n_rows == len(eq_active)
    assert ds_via_mask.row_specs == ds_via_perm.row_specs
    assert all(not spec[1].startswith("af_cr_only__") for spec in ds_via_mask.row_specs)

    b_mask = ds_via_mask.get_batch(np.array([0, 1]))
    b_perm = ds_via_perm.get_batch(np.array([0, 1]))
    assert isinstance(b_mask, dict) and isinstance(b_perm, dict)
    assert torch.allclose(b_mask["x"], b_perm["x"], equal_nan=True)
    assert torch.equal(b_mask["mask"], b_perm["mask"])

    # Wrong-length active_row_mask raises ValueError
    with pytest.raises(ValueError, match="active_row_mask"):
        Cnn1VoteDataset(
            panel,
            days,
            ["equity"] * len(days),
            window_days=8,
            row_mode="cross_section",
            cs_tables=cs_tables,
            active_row_mask=np.ones(len(eq_specs) + 1, dtype=bool),
        )

    # Full mode also supports active_row_mask
    full_ds_all = Cnn1VoteDataset(
        panel, days, ["equity"] * len(days), window_days=8, row_mode="full"
    )
    full_mask = np.arange(full_ds_all.n_rows) % 2 == 0
    full_ds_sub = Cnn1VoteDataset(
        panel,
        days,
        ["equity"] * len(days),
        window_days=8,
        row_mode="full",
        include_market_flag=False,
        active_row_mask=full_mask,
    )
    assert full_ds_sub.n_rows == int(full_mask.sum())
    t_sub = full_ds_sub.get_batch(np.array([0]))
    assert isinstance(t_sub, torch.Tensor)
    assert t_sub.shape == (1, 2, int(full_mask.sum()), 8)


@pytest.mark.parametrize("conv_dim", [2, 1])
@pytest.mark.parametrize("use_spp", [True, False])
def test_vote_cnn1_2ch_forward_backward_and_scaler(conv_dim: int, use_spp: bool) -> None:
    """VoteCnn1(in_channels=2) works with {x, mask} dict, (B,2,H,W) tensor, and StreamingScaler."""
    cfg = VoteCnn1Cfg(
        window_days=8,
        channels=[4, 8],
        kernel=3,
        pool=2,
        conv_dim=conv_dim,  # type: ignore[arg-type]
        use_spp=use_spp,
        spp_levels=[1, 2],
        activation="silu",
        micro_batch=4,
    )
    model = VoteCnn1(in_channels=2, cfg=cfg, dropout=0.1)
    assert model.in_channels == 2

    # 1. Dict batch {x, mask} with NaNs in x
    x_raw = torch.randn(3, 1, 10, 8)
    x_raw[0, 0, 2, 3] = float("nan")
    mask = torch.isfinite(x_raw).float()
    logits_dict = model(x=x_raw, mask=mask)
    assert logits_dict.shape == (3, 3)
    assert torch.isfinite(logits_dict).all()
    logits_dict.pow(2).mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )

    # 2. Raw 2-channel tensor (B, 2, H, W) matches dict forward with same cleaned x & mask
    model.eval()
    clean_x = torch.nan_to_num(x_raw, nan=0.0)
    x_2ch = torch.cat([clean_x, mask], dim=1)
    with torch.no_grad():
        out_dict = model(x=x_raw, mask=mask)
        out_2ch = model(x_2ch)
    assert torch.allclose(out_dict, out_2ch, atol=1e-6)

    # 3. StreamingScaler scales only "x" and passes {"x", "mask"} through _forward_model cleanly
    panel = _make_split_panel(n_days=24, seed=5)
    days = np.arange(8, 24, dtype=np.int64)
    ds = Cnn1VoteDataset(
        panel,
        days,
        ["equity"] * len(days),
        window_days=8,
        row_mode="cross_section",
        return_dict=True,
        include_market_flag=False,
    )
    scaler = StreamingScaler.fit_batches(ds, np.arange(0, 10), batch_size=4)
    raw_batch = ds.get_batch(np.array([10, 11]))
    assert isinstance(raw_batch, dict)
    scaled_batch = _apply_scaler(raw_batch, scaler)
    assert set(scaled_batch.keys()) == {"x", "mask"}
    assert torch.equal(scaled_batch["mask"], raw_batch["mask"])
    with torch.no_grad():
        out_scaled = _forward_model(model, scaled_batch)
    assert out_scaled.shape == (2, 3)
    assert torch.isfinite(out_scaled).all()

    # 4. Providing market_flag without mask still raises ValueError
    with pytest.raises(ValueError, match="market_flag cannot be provided without mask"):
        model(x=x_raw, mask=None, market_flag=torch.zeros_like(mask))


def test_train_separate_equity_and_crypto_2ch_models_end_to_end() -> None:
    """train_cnn1_one and train_cnn1_seeds train separate 2-channel equity/crypto models cleanly."""
    panel = _make_split_panel(n_days=44, seed=19)
    cs_tables = build_market_cross_section_tables(panel)
    days = np.arange(10, 44, dtype=np.int64)
    y = np.zeros(len(days), dtype=np.int64)
    y[::4] = 1
    y[2::4] = -1
    inner = Inner(fit=np.arange(0, 22), val=np.arange(22, 28), cal=np.arange(28, 34))
    fit_panel_days = days[inner.fit]

    eq_active = active_market_row_indices(cs_tables["equity"][0], fit_panel_days)
    cr_active = active_market_row_indices(cs_tables["crypto"][0], fit_panel_days)

    ds_eq = Cnn1VoteDataset(
        panel,
        days,
        ["equity"] * len(days),
        window_days=8,
        row_mode="cross_section",
        cs_tables=cs_tables,
        custom_row_perm=eq_active,
        return_dict=True,
        include_market_flag=False,
    )
    ds_cr = Cnn1VoteDataset(
        panel,
        days,
        ["crypto"] * len(days),
        window_days=8,
        row_mode="cross_section",
        cs_tables=cs_tables,
        custom_row_perm=cr_active,
        return_dict=True,
        include_market_flag=False,
    )

    cfg = VoteCnn1Cfg(
        window_days=8,
        channels=[4, 8],
        kernel=3,
        pool=2,
        spp_levels=[1, 2],
        activation="silu",
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
        micro_batch=8,
    )
    ms = _tiny_ms(weight_decay=5e-2, max_epochs=3, patience=2, seeds=2, batch_size=8)
    plan = DevicePlan("cpu", None, False, False)

    # Equity via train_cnn1_one
    fit_eq = train_cnn1_one(
        lambda: VoteCnn1(2, cfg, dropout=ms.dropout),
        ds_eq,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=8,
        class_weight_mode="sqrt_balanced",
        directional_loss_weight=0.25,
        focal_gamma=1.5,
    )
    assert np.isfinite(fit_eq.temperature) and fit_eq.temperature > 0.0
    probs_eq = fit_eq.predict_for(ds_eq, inner.cal, batch_size=8)
    assert probs_eq.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(probs_eq))
    np.testing.assert_allclose(probs_eq.sum(axis=1), 1.0, atol=1e-5)

    # Crypto via train_cnn1_seeds
    fits_cr = train_cnn1_seeds(
        lambda: VoteCnn1(2, cfg, dropout=ms.dropout),
        ds_cr,
        y,
        inner,
        ms,
        plan,
        base_seed=10,
        batch_size=8,
        class_weight_mode="sqrt_balanced",
        directional_loss_weight=0.25,
        focal_gamma=1.5,
    )
    assert len(fits_cr) == 2
    for fit in fits_cr:
        assert np.isfinite(fit.temperature) and fit.temperature > 0.0
        probs_cr = fit.predict_for(ds_cr, inner.cal, batch_size=8)
        assert probs_cr.shape == (len(inner.cal), 3)
        assert np.all(np.isfinite(probs_cr))
        np.testing.assert_allclose(probs_cr.sum(axis=1), 1.0, atol=1e-5)


def test_backward_compatibility_3ch_with_market_flag() -> None:
    """Default include_market_flag=True and VoteCnn1(in_channels=3) remain unchanged."""
    panel = _make_split_panel(n_days=24, seed=13)
    days = np.arange(8, 24, dtype=np.int64)
    mkts = ["equity" if i % 2 == 0 else "crypto" for i in range(len(days))]

    ds_dict = Cnn1VoteDataset(
        panel, days, mkts, window_days=8, row_mode="cross_section", return_dict=True
    )
    assert ds_dict.include_market_flag is True
    assert ds_dict.in_channels == 3
    bd = ds_dict.get_batch(np.array([0, 1]))
    assert isinstance(bd, dict)
    assert set(bd.keys()) == {"x", "mask", "market_flag"}
    assert float(bd["market_flag"][0].mean()) == 0.0
    assert float(bd["market_flag"][1].mean()) == 1.0

    ds_t = Cnn1VoteDataset(
        panel, days, mkts, window_days=8, row_mode="cross_section", return_dict=False
    )
    bt = ds_t.get_batch(np.array([0, 1]))
    assert isinstance(bt, torch.Tensor)
    assert bt.shape == (2, 3, ds_t.n_rows, 8)

    cfg = VoteCnn1Cfg(
        window_days=8, channels=[4, 8], kernel=3, pool=2, spp_levels=[1, 2], micro_batch=4
    )
    model = VoteCnn1(in_channels=3, cfg=cfg, dropout=0.0)
    model.eval()
    with torch.no_grad():
        out_dict = model(**bd)
        out_t = model(bt)
    assert out_dict.shape == (2, 3)
    assert torch.allclose(out_dict, out_t, atol=1e-6)
