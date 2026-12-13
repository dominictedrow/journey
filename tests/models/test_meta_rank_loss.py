"""Tests for EXP-025 cross-sectional ranking loss in MetaLearner."""

from __future__ import annotations

import pytest
import torch

from qt.models.meta.model import (
    cross_sectional_rank_loss,
    masked_huber_loss,
    meta_composite_loss,
)


def test_listnet_rank_loss_orders_predictions_and_ignores_padding() -> None:
    target = torch.tensor([[0.5, -0.2, 1.2, float("nan")], [0.1, 0.9, -0.5, 0.0]])
    valid = torch.tensor([[True, True, True, False], [True, True, True, False]])

    good_pred = torch.tensor([[0.6, -0.3, 1.5, 999.0], [0.2, 1.1, -0.8, -999.0]])
    bad_pred = torch.tensor([[-0.6, 0.3, -1.5, 999.0], [-0.2, -1.1, 0.8, -999.0]])

    loss_good = cross_sectional_rank_loss(good_pred, target, valid, kind="listnet", temperature=1.0)
    loss_bad = cross_sectional_rank_loss(bad_pred, target, valid, kind="listnet", temperature=1.0)
    assert torch.isfinite(loss_good) and torch.isfinite(loss_bad)
    assert float(loss_good) < float(loss_bad)

    # Padded values must not affect loss or gradients.
    good_pred_alt = good_pred.clone()
    good_pred_alt[0, 3] = -12345.0
    good_pred_alt[1, 3] = 54321.0
    loss_alt = cross_sectional_rank_loss(
        good_pred_alt, target, valid, kind="listnet", temperature=1.0
    )
    assert torch.allclose(loss_good, loss_alt, atol=1e-6)


def test_corr_rank_loss_differentiable_ic_proxy() -> None:
    target = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    valid = torch.tensor([[True, True, True, True]])

    perfect = torch.tensor([[2.0, 4.0, 6.0, 8.0]], requires_grad=True)
    inverted = torch.tensor([[8.0, 6.0, 4.0, 2.0]])

    l_perf = cross_sectional_rank_loss(perfect, target, valid, kind="corr")
    l_inv = cross_sectional_rank_loss(inverted, target, valid, kind="corr")
    assert float(l_perf) < 1e-4
    assert float(l_inv) > 1.99
    l_perf.backward()
    assert perfect.grad is not None and torch.isfinite(perfect.grad).all()


def test_rank_loss_handles_single_valid_asset_and_composite_zero_weight() -> None:
    pred = torch.tensor([[0.5, 0.1, 0.2]], requires_grad=True)
    target = torch.tensor([[1.0, float("nan"), float("nan")]])
    valid = torch.tensor([[True, False, False]])

    rl = cross_sectional_rank_loss(pred, target, valid, kind="listnet")
    assert float(rl) == 0.0
    rl.backward()
    assert pred.grad is not None and torch.all(pred.grad == 0.0)

    p2 = torch.tensor([[0.5, -0.3, 0.8]], requires_grad=True)
    t2 = torch.tensor([[0.4, -0.1, 0.9]])
    v2 = torch.tensor([[True, True, True]])
    huber = masked_huber_loss(p2, t2, v2, delta=0.5)
    comp0 = meta_composite_loss(p2, t2, v2, huber_delta=0.5, rank_loss_weight=0.0)
    comp_pos = meta_composite_loss(
        p2, t2, v2, huber_delta=0.5, rank_loss_weight=0.5, rank_loss_type="listnet"
    )
    assert torch.allclose(huber, comp0)
    assert float(comp_pos) > float(huber)
    comp_pos.backward()
    assert p2.grad is not None and torch.isfinite(p2.grad).all()


def test_rank_loss_rejects_invalid_args() -> None:
    p = torch.zeros((1, 2))
    t = torch.zeros((1, 2))
    v = torch.ones((1, 2), dtype=torch.bool)
    with pytest.raises(ValueError, match="temperature"):
        cross_sectional_rank_loss(p, t, v, temperature=0.0)
    with pytest.raises(ValueError, match="rank_loss_type"):
        cross_sectional_rank_loss(p, t, v, kind="unknown")
