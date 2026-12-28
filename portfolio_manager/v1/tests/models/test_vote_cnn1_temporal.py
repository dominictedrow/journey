"""Tests for EXP-027 1D Temporal Residual CNN upgrade to vote_cnn1."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn1Cfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import StreamingScaler
from qt.models.votes.cnn1 import (
    Cnn1VoteDataset,
    SpatialPyramidPool1d,
    VoteCnn1,
    _make_warmup_cosine_scheduler,
    active_market_row_indices,
    build_market_cross_section_tables,
    filter_active_market_rows,
    fit_cnn1_scaler,
    masked_aux_huber_loss,
    train_cnn1_one,
    train_cnn1_seeds,
)
from qt.models.votes.data import VotePanel


def _tiny_ms(**overrides: Any) -> ModelSettings:
    base: dict[str, Any] = {
        "kind": "vote",
        "lr": 3e-3,
        "weight_decay": 1e-2,
        "grad_clip": 1.0,
        "dropout": 0.1,
        "max_epochs": 4,
        "patience": 4,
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


def _make_panel(n_days: int = 44, seed: int = 31) -> VotePanel:
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, 23, 0, tzinfo=UTC)
    dates = np.array(
        [
            np.datetime64((start + timedelta(days=i)).replace(tzinfo=None), "ns")
            for i in range(n_days)
        ],
        dtype="datetime64[ns]",
    )
    # 4 assets (2 equity, 2 crypto), 4 asset features including xs_rank and xs_sector_rank
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, 4, 4)).astype(np.float32)
    raw_asset[:, 2:, 1] = np.nan  # equity-only
    raw_market = rng.normal(0.0, 1.0, size=(n_days, 2)).astype(np.float32)
    news_meta = np.zeros((n_days, 4, 3), dtype=np.float32)
    return VotePanel(
        dates=dates,
        asset_ids=np.arange(1, 5, dtype=np.int64),
        asset_features=["ret_5d", "eq_only", "rank_mom", "sec_rank_val"],
        market_features=["vix", "dxy"],
        feature_families={
            "ret_5d": "price",
            "eq_only": "fundamentals",
            "rank_mom": "xs_rank",
            "sec_rank_val": "xs_sector_rank",
            "vix": "macro",
            "dxy": "macro",
        },
        raw_asset=raw_asset,
        adj_asset=raw_asset.copy(),
        raw_market=raw_market,
        adj_market=raw_market.copy(),
        news_meta=news_meta,
        asset_classes=["equity", "equity", "crypto", "crypto"],
    )


def test_active_market_row_indices_drop_families_and_pit() -> None:
    """Drops xs_rank/xs_sector_rank and fit-fold all-NaN rows without val/test leakage."""
    # Shape (T=30, H=6):
    # col 0: price, always finite -> KEEP
    # col 1: xs_rank, always finite -> DROP (family)
    # col 2: xs_sector_rank, always finite -> DROP (family)
    # col 3: macro, all-NaN on train [0..19], finite on val [20..29] -> DROP (PIT)
    # col 4: fundamentals, single finite on train day 3 -> KEEP
    # col 5: price, all-NaN everywhere -> DROP
    table = np.full((30, 6), np.nan, dtype=np.float32)
    table[:, 0] = 1.0
    table[:, 1] = 0.5
    table[:, 2] = 0.5
    table[20:, 3] = 2.0
    table[3, 4] = -1.5
    specs = [
        ("price", "ret_5d__mean", -1),
        ("xs_rank", "rank_mom__mean", -1),
        ("xs_sector_rank", "sec_rank_val__mean", -1),
        ("macro", "vix", -1),
        ("fundamentals", "pe__p50", -1),
        ("price", "empty__std", -1),
    ]
    train_days = np.arange(0, 20, dtype=np.int64)
    drop_fams = ("xs_rank", "xs_sector_rank")

    kept = active_market_row_indices(
        table, train_days, specs=specs, drop_families=drop_fams
    )
    np.testing.assert_array_equal(kept, np.array([0, 4], dtype=np.int64))

    kept_helper = filter_active_market_rows(table, specs, train_days, drop_families=drop_fams)
    np.testing.assert_array_equal(kept_helper, kept)

    # Without drop_families, xs_rank and xs_sector_rank are still kept (backward compat)
    kept_no_drop = active_market_row_indices(table, train_days)
    np.testing.assert_array_equal(kept_no_drop, np.array([0, 1, 2, 4], dtype=np.int64))

    # Validation errors
    with pytest.raises(ValueError, match="specs must be provided"):
        active_market_row_indices(table, train_days, drop_families=drop_fams)
    with pytest.raises(ValueError, match="specs length"):
        active_market_row_indices(table, train_days, specs=specs[:-1], drop_families=drop_fams)


def test_fit_cnn1_scaler_per_row_broadcast_and_save_load(tmp_path: Path) -> None:
    """per_row scaler produces (1, H, 1) stats matching (batch, W) finite stats and round-trips."""
    panel = _make_panel(n_days=30, seed=5)
    # Inject NaNs and a constant row and an all-NaN row via custom table
    cs_tables = build_market_cross_section_tables(panel)
    eq_mat, eq_specs = cs_tables["equity"]
    eq_mat = eq_mat.copy()
    eq_mat[:, 0] = 7.0  # constant row -> std falls back to 1.0
    eq_mat[:, 1] = np.nan  # all-NaN row -> mean=0.0, std=1.0
    eq_mat[5:12, 2] = np.nan  # partial NaNs
    cs_tables["equity"] = (eq_mat, eq_specs)

    days = np.arange(8, 28, dtype=np.int64)
    ds = Cnn1VoteDataset(
        panel,
        days,
        ["equity"] * len(days),
        window_days=8,
        row_mode="cross_section",
        cs_tables=cs_tables,
        return_dict=True,
        include_market_flag=False,
    )
    fit_idx = np.arange(0, 14, dtype=np.int64)
    scaler = fit_cnn1_scaler(ds, fit_idx, batch_size=5, scaler_mode="per_row")

    assert scaler.mean.shape == (1, ds.n_rows, 1)
    assert scaler.std.shape == (1, ds.n_rows, 1)
    assert scaler.mean.dtype == np.float32
    assert scaler.std.dtype == np.float32

    # Verify exact match against naive full-batch reference over (B, W)
    full_x = ds.get_batch(fit_idx)["x"].numpy().astype(np.float64)  # (B, 1, H, W)
    for h in range(ds.n_rows):
        vals = full_x[:, 0, h, :]
        fin = vals[np.isfinite(vals)]
        if len(fin) == 0:
            exp_m, exp_s = 0.0, 1.0
        else:
            exp_m = float(fin.mean())
            s = float(fin.std(ddof=0))
            exp_s = s if s > 1e-8 else 1.0
        assert np.isclose(scaler.mean[0, h, 0], exp_m, atol=1e-5)
        assert np.isclose(scaler.std[0, h, 0], exp_s, atol=1e-5)

    # Broadcasts cleanly over (B, 1, H, W) in transform_tensor
    batch = ds.get_batch(np.array([14, 15, 16]))
    assert isinstance(batch, dict)
    scaled = scaler.transform_tensor(batch["x"])
    assert scaled.shape == batch["x"].shape
    assert torch.isfinite(scaled).all()
    # Constant row 0 becomes 0.0 everywhere
    assert torch.allclose(scaled[:, 0, 0, :], torch.zeros_like(scaled[:, 0, 0, :]), atol=1e-6)
    # All-NaN row 1 becomes 0.0 everywhere
    assert torch.allclose(scaled[:, 0, 1, :], torch.zeros_like(scaled[:, 0, 1, :]), atol=1e-6)

    # Save / load round-trip
    out_path = tmp_path / "scaler_per_row.npz"
    scaler.save(out_path)
    loaded = StreamingScaler.load(out_path)
    assert loaded.mean.shape == (1, ds.n_rows, 1)
    assert loaded.std.shape == (1, ds.n_rows, 1)
    np.testing.assert_array_equal(loaded.mean, scaler.mean)
    np.testing.assert_array_equal(loaded.std, scaler.std)

    # Pixel mode still produces (1, H, W)
    px_scaler = fit_cnn1_scaler(ds, fit_idx, batch_size=5, scaler_mode="pixel")
    assert px_scaler.mean.shape == (1, ds.n_rows, 8)

    with pytest.raises(ValueError, match="unsupported scaler_mode"):
        fit_cnn1_scaler(ds, fit_idx, batch_size=5, scaler_mode="bad_mode")


@pytest.mark.parametrize("use_spp", [False, True])
@pytest.mark.parametrize("width", [32, 5, 1])
def test_vote_cnn1_temporal_1d_forward_aux_and_gradients(use_spp: bool, width: int) -> None:
    """VoteCnn1(temporal_1d=True, conv_dim=1) forward, aux head, and gradient flow."""
    cfg = VoteCnn1Cfg(
        window_days=width,
        channels=[16, 32, 32, 64],
        kernel=3,
        pool=2,
        activation="silu",
        spp_levels=[1, 2, 4],
        use_spp=use_spp,
        conv_dim=1,
        temporal_1d=True,
        scaler_mode="per_row",
        warmup_frac=0.1,
        micro_batch=4,
    )
    n_rows = 18
    model = VoteCnn1(in_channels=2, cfg=cfg, dropout=0.1, n_rows=n_rows)
    assert model.temporal_1d is True
    assert model.n_rows == n_rows
    if use_spp:
        assert isinstance(model.spp, SpatialPyramidPool1d)
        assert model.pooled_dim == 64 * (1 + 2 + 4)
    else:
        assert model.spp is None
        assert model.pooled_dim == 2 * 64

    # Dict forward with NaNs and return_aux=True/False
    x_raw = torch.randn(4, 1, n_rows, width)
    x_raw[0, 0, 3, 0] = float("nan")
    mask = torch.isfinite(x_raw).float()

    logits_train, aux_train = model(x=x_raw, mask=mask, return_aux=True)
    assert logits_train.shape == (4, 3)
    assert aux_train.shape == (4,)
    assert torch.isfinite(logits_train).all()
    assert torch.isfinite(aux_train).all()

    loss = F.cross_entropy(logits_train, torch.tensor([0, 1, 2, 1])) + 0.35 * masked_aux_huber_loss(
        aux_train, torch.tensor([0.5, -0.3, float("nan"), 1.2])
    )
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"

    # Eval mode: dict forward matches raw 2-channel tensor forward and return_aux=False matches
    model.eval()
    clean_x = torch.nan_to_num(x_raw, nan=0.0)
    x_2ch = torch.cat([clean_x, mask], dim=1)
    with torch.no_grad():
        out_only = model(x=x_raw, mask=mask, return_aux=False)
        out_logits, out_aux = model(x=x_raw, mask=mask, return_aux=True)
        out_tensor = model(x_2ch, return_aux=False)
    assert isinstance(out_only, torch.Tensor)
    assert torch.allclose(out_only, out_logits, atol=1e-6)
    assert torch.allclose(out_only, out_tensor, atol=1e-6)
    assert out_aux.shape == (4,)

    # Validation checks
    with pytest.raises(ValueError, match="n_rows"):
        VoteCnn1(in_channels=2, cfg=cfg, n_rows=None)
    with pytest.raises(ValueError, match="expects"):
        model(torch.randn(2, 2, n_rows + 1, width))

    bad_cfg = VoteCnn1Cfg(
        window_days=8,
        channels=[8, 16],
        kernel=3,
        pool=2,
        spp_levels=[1, 2],
        conv_dim=2,
        temporal_1d=True,
        micro_batch=4,
    )
    with pytest.raises(ValueError, match="conv_dim=1"):
        VoteCnn1(in_channels=2, cfg=bad_cfg, n_rows=10)


def test_warmup_cosine_scheduler_curve() -> None:
    """Warmup ramps 0.05 -> 1.0 linearly over warmup_steps, then cosine decays 1.0 -> 0.05."""
    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = _make_warmup_cosine_scheduler(opt, total_steps=100, warmup_frac=0.1)

    lrs: list[float] = []
    for _ in range(101):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    assert np.isclose(lrs[0], 0.05, atol=1e-6)
    assert np.isclose(lrs[5], 0.525, atol=1e-6)
    assert np.isclose(lrs[10], 1.0, atol=1e-6)
    assert np.isclose(lrs[55], 0.525, atol=1e-6)
    assert np.isclose(lrs[100], 0.05, atol=1e-6)
    assert max(lrs) == pytest.approx(1.0, abs=1e-6)
    assert min(lrs) == pytest.approx(0.05, abs=1e-6)


def test_train_cnn1_temporal_1d_per_row_and_warmup_end_to_end() -> None:
    """train_cnn1_one and train_cnn1_seeds run cleanly with temporal_1d, per_row, and warmup."""
    panel = _make_panel(n_days=44, seed=41)
    cs_tables = build_market_cross_section_tables(panel)
    days = np.arange(10, 44, dtype=np.int64)
    y = np.zeros(len(days), dtype=np.int64)
    y[::4] = 1
    y[2::4] = -1
    y_cont = np.linspace(-1.0, 1.0, len(days), dtype=np.float32)
    y_cont[::7] = np.nan

    inner = Inner(fit=np.arange(0, 22), val=np.arange(22, 28), cal=np.arange(28, 34))
    fit_panel_days = days[inner.fit]
    eq_mat, eq_specs = cs_tables["equity"]
    active = active_market_row_indices(
        eq_mat,
        fit_panel_days,
        specs=eq_specs,
        drop_families=("xs_rank", "xs_sector_rank"),
    )
    assert len(active) < len(eq_specs)

    ds = Cnn1VoteDataset(
        panel,
        days,
        ["equity"] * len(days),
        window_days=8,
        row_mode="cross_section",
        cs_tables=cs_tables,
        custom_row_perm=active,
        return_dict=True,
        include_market_flag=False,
    )
    assert all(s[0] not in ("xs_rank", "xs_sector_rank") for s in ds.row_specs)

    cfg = VoteCnn1Cfg(
        window_days=8,
        channels=[16, 32, 32, 64],
        kernel=3,
        pool=2,
        activation="silu",
        spp_levels=[1, 2, 4],
        use_spp=False,
        conv_dim=1,
        temporal_1d=True,
        drop_constant_families=["xs_rank", "xs_sector_rank"],
        scaler_mode="per_row",
        warmup_frac=0.1,
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
        aux_ret_loss_weight=0.35,
        separate_market_models=True,
        micro_batch=8,
    )
    ms = _tiny_ms(max_epochs=3, patience=3, seeds=2, batch_size=8)
    plan = DevicePlan("cpu", None, False, False)

    fit_one = train_cnn1_one(
        lambda: VoteCnn1(2, cfg, dropout=ms.dropout, n_rows=ds.n_rows),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=8,
        scaler_mode="per_row",
        warmup_frac=0.1,
        class_weight_mode="sqrt_balanced",
        directional_loss_weight=0.25,
        focal_gamma=1.5,
        y_cont=y_cont,
        aux_ret_loss_weight=0.35,
    )
    assert fit_one.scaler is not None
    assert fit_one.scaler.mean.shape == (1, ds.n_rows, 1)
    assert fit_one.scaler.std.shape == (1, ds.n_rows, 1)
    assert all(np.isfinite(fit_one.history))
    probs = fit_one.predict_for(ds, inner.cal, batch_size=8)
    assert probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    reloaded = VoteCnn1(2, cfg, dropout=ms.dropout, n_rows=ds.n_rows)
    reloaded.load_state_dict(fit_one.model.state_dict(), strict=True)

    # train_cnn1_seeds infers scaler_mode & warmup_frac from model.cfg when omitted
    fits = train_cnn1_seeds(
        lambda: VoteCnn1(2, cfg, dropout=ms.dropout, n_rows=ds.n_rows),
        ds,
        y,
        inner,
        ms,
        plan,
        base_seed=10,
        batch_size=8,
        class_weight_mode="sqrt_balanced",
        directional_loss_weight=0.25,
        focal_gamma=1.5,
        y_cont=y_cont,
    )
    assert len(fits) == 2
    for fit in fits:
        assert fit.scaler is not None
        assert fit.scaler.mean.shape == (1, ds.n_rows, 1)
        p = fit.predict_for(ds, inner.cal, batch_size=8)
        assert p.shape == (len(inner.cal), 3) and np.all(np.isfinite(p))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-5)
