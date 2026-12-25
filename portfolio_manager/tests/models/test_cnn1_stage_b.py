"""Stage B4 unit tests for vote_cnn1 2x scale, silu/mish activations, sqrt_balanced & focal loss."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn1Cfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.votes.cnn1 import (
    Cnn1VoteDataset,
    VoteCnn1,
    _compute_class_weights,
    cnn1_vote_loss,
    train_cnn1_seeds,
)
from qt.models.votes.data import VotePanel


def _tiny_ms(**overrides: Any) -> ModelSettings:
    base: dict[str, Any] = {
        "kind": "vote",
        "lr": 5e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "dropout": 0.0,
        "max_epochs": 4,
        "patience": 3,
        "min_delta": 0.0,
        "val_frac": 0.15,
        "cal_frac": 0.10,
        "batch_size": 8,
        "accum_steps": 1,
        "seeds": 1,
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


def _make_synthetic_panel(
    n_days: int = 40,
    n_assets: int = 4,
    n_af: int = 2,
    n_mf: int = 2,
    seed: int = 11,
) -> VotePanel:
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, 23, 0, tzinfo=UTC)
    dates = np.array(
        [
            np.datetime64((start + timedelta(days=i)).replace(tzinfo=None), "ns")
            for i in range(n_days)
        ],
        dtype="datetime64[ns]",
    )
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_assets, n_af)).astype(np.float32)
    raw_market = rng.normal(0.0, 1.0, size=(n_days, n_mf)).astype(np.float32)
    news_meta = np.zeros((n_days, n_assets, 3), dtype=np.float32)
    return VotePanel(
        dates=dates,
        asset_ids=np.arange(1, n_assets + 1, dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_af)],
        market_features=[f"mf_{i}" for i in range(n_mf)],
        feature_families={f"af_{i}": "returns" for i in range(n_af)},
        raw_asset=raw_asset,
        adj_asset=raw_asset.copy(),
        raw_market=raw_market,
        adj_market=raw_market.copy(),
        news_meta=news_meta,
        asset_classes=["equity", "equity", "crypto", "crypto"],
    )


@pytest.mark.parametrize(
    ("activation", "expected_cls"),
    [("silu", nn.SiLU), ("mish", nn.Mish)],
)
def test_vote_cnn1_2x_scale_silu_and_mish_forward_backward(
    activation: str,
    expected_cls: type[nn.Module],
) -> None:
    """VoteCnn1 builds at 2x scale ([64, 128, 256, 512]) with >6M params for silu/mish."""
    cfg = VoteCnn1Cfg(
        window_days=64,
        channels=[64, 128, 256, 512],
        kernel=3,
        pool=2,
        spp_levels=[1, 2, 4],
        activation=activation,  # type: ignore[arg-type]
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
        micro_batch=32,
    )
    model = VoteCnn1(in_channels=3, cfg=cfg, dropout=0.1)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 6_000_000
    assert any(isinstance(m, expected_cls) for m in model.modules())

    x = torch.randn(2, 3, 16, 16)
    logits = model(x)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()

    loss = logits.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_compute_class_weights_sqrt_balanced_gentler_than_balanced() -> None:
    """sqrt_balanced on 83%/8.5%/8.5% is strictly gentler than balanced and has mean 1.0."""
    # 1000 samples: 85 down (-1), 830 flat (0), 85 up (+1)
    y_fit = np.array([-1] * 85 + [0] * 830 + [1] * 85, dtype=np.int64)
    assert _compute_class_weights(y_fit, "none") is None

    w_bal = _compute_class_weights(y_fit, "balanced")
    w_sqrt = _compute_class_weights(y_fit, "sqrt_balanced")
    assert w_bal is not None and w_sqrt is not None
    assert w_sqrt.shape == (3,) and w_sqrt.dtype == np.float32
    assert np.isclose(float(w_sqrt.mean()), 1.0, atol=1e-6)
    assert np.isclose(w_sqrt[0], w_sqrt[2], atol=1e-6)

    # Ratio of minority to majority weight is strictly smaller under sqrt_balanced than balanced
    ratio_bal = float(w_bal[0] / w_bal[1])
    ratio_sqrt = float(w_sqrt[0] / w_sqrt[1])
    assert 1.0 < ratio_sqrt < ratio_bal
    assert np.isclose(ratio_sqrt, np.sqrt(ratio_bal), rtol=1e-5)

    # Absent class receives 1.0 while present classes average to 1.0
    y_missing = np.array([0] * 90 + [1] * 10, dtype=np.int64)
    w_miss = _compute_class_weights(y_missing, "sqrt_balanced")
    assert w_miss is not None
    assert np.isclose(w_miss[0], 1.0, atol=1e-6)
    assert np.isclose(float(w_miss[[1, 2]].mean()), 1.0, atol=1e-6)


def test_cnn1_vote_loss_focal_gamma_matches_ce_and_downweights_easy() -> None:
    """focal_gamma=0.0 matches F.cross_entropy; focal_gamma=1.5 down-weights easy examples."""
    torch.manual_seed(0)
    logits = torch.tensor(
        [
            [0.1, 4.0, -0.2],  # easy flat (class 1)
            [0.0, 3.5, 0.1],   # easy flat (class 1)
            [-0.1, 0.2, 0.1],  # hard up (class 2)
            [0.2, 0.1, -0.1],  # hard down (class 0)
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([1, 1, 2, 0], dtype=torch.int64)
    cw = torch.tensor([1.3, 0.4, 1.3], dtype=torch.float32)

    loss_ce = cnn1_vote_loss(logits, targets, class_weights=cw, focal_gamma=0.0)
    ref_ce = F.cross_entropy(logits, targets, weight=cw)
    assert torch.allclose(loss_ce, ref_ce, atol=1e-6)

    # Easy high-confidence examples should have strictly smaller loss under focal_gamma=1.5
    easy_logits = torch.tensor(
        [[0.0, 4.0, 0.0], [0.0, 4.5, 0.0], [0.0, 5.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    easy_targets = torch.tensor([1, 1, 1], dtype=torch.int64)
    easy_ce = cnn1_vote_loss(easy_logits, easy_targets, focal_gamma=0.0)
    easy_focal = cnn1_vote_loss(easy_logits, easy_targets, focal_gamma=1.5)
    assert easy_focal.item() < easy_ce.item()

    # Focal + class weights + directional auxiliary loss yields finite gradients
    loss_focal = cnn1_vote_loss(
        logits,
        targets,
        class_weights=cw,
        directional_loss_weight=0.25,
        focal_gamma=1.5,
    )
    assert torch.isfinite(loss_focal)
    loss_focal.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_train_cnn1_seeds_end_to_end_silu_sqrt_balanced_focal() -> None:
    """train_cnn1_seeds runs end-to-end with silu, sqrt_balanced, and focal_gamma=1.5."""
    panel = _make_synthetic_panel(n_days=40, n_assets=4, n_af=2, n_mf=2, seed=21)
    days = np.arange(10, 40, dtype=np.int64)
    mkts = ["equity" if i % 2 == 0 else "crypto" for i in range(len(days))]
    y = np.zeros(len(days), dtype=np.int64)
    y[::5] = 1
    y[2::5] = -1

    ds = Cnn1VoteDataset(
        panel, days, mkts, window_days=8, row_mode="cross_section", return_dict=True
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
    inner = Inner(fit=np.arange(0, 20), val=np.arange(20, 25), cal=np.arange(25, 30))
    ms = _tiny_ms(max_epochs=3, patience=2, seeds=1, batch_size=8)
    plan = DevicePlan("cpu", None, False, False)

    fits = train_cnn1_seeds(
        lambda: VoteCnn1(3, cfg, dropout=0.0),
        ds,
        y,
        inner,
        ms,
        plan,
        batch_size=8,
        class_weight_mode="sqrt_balanced",
        directional_loss_weight=0.25,
        focal_gamma=1.5,
    )
    assert len(fits) == 1
    probs = fits[0].predict_for(ds, inner.cal, batch_size=8)
    assert probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
