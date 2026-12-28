"""Unit tests for vote_cnn2 upgraded loss function and streaming trainer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn2Cfg
from qt.models.train.calibrate import apply_temperature
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import (
    FittedStreaming,
    predict_streaming_ensemble,
    train_streaming_one,
)
from qt.models.votes import cnn2 as cnn2_mod
from qt.models.votes.cnn1 import _compute_class_weights, cnn1_vote_loss
from qt.models.votes.cnn2 import (
    CNN2_NUM_CHANNELS,
    ArticleDigestRecord,
    AssetMeta,
    ClosedKeywordVocab,
    Cnn2VoteDataset,
    VoteCnn2,
    order_cnn2_assets,
    train_cnn2_one,
    train_cnn2_seeds,
)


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


def _tiny_cnn2_cfg(**overrides: Any) -> VoteCnn2Cfg:
    base: dict[str, Any] = {
        "window_days": 5,
        "channels": [4, 8],
        "kernel": 3,
        "pool": 2,
        "activation": "gelu",
        "init": "xavier_normal",
        "spp_levels": [1, 2],
        "use_spp": True,
        "vocab_top_k": 8,
        "include_crypto_rows": True,
        "min_news_months": 0,
        "micro_batch": 8,
    }
    base.update(overrides)
    return VoteCnn2Cfg(**base)


def _make_imbalanced_cnn2_problem(
    n_days: int = 60,
    seed: int = 7,
) -> tuple[Cnn2VoteDataset, np.ndarray, Inner, VoteCnn2Cfg]:
    """Build a synthetic Cnn2VoteDataset with ~83% flat (0), ~8.5% down (-1), ~8.5% up (+1)."""
    rng = np.random.default_rng(seed)
    assets = order_cnn2_assets(
        [
            AssetMeta(asset_id=1, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=2, ticker="MSFT", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=3, ticker="JPM", asset_class="equity", gics_sector="Financials"),
            AssetMeta(asset_id=4, ticker="BTC", asset_class="crypto", gics_sector=None),
        ],
        include_crypto_rows=True,
    )
    vocab_terms = [
        "earnings",
        "fed",
        "inflation",
        "rally",
        "selloff",
        "guidance",
        "downgrade",
        "breakout",
    ]
    # Construct ~83% flat (0), ~8.5% down (-1), ~8.5% up (+1) labels across 60 samples.
    # 50 flat, 5 down, 5 up => 83.3% flat, 8.33% down, 8.33% up.
    y = np.zeros(n_days, dtype=np.int64)
    down_idx = [3, 15, 27, 43, 53]
    up_idx = [7, 19, 31, 47, 57]
    for i in down_idx:
        if i < n_days:
            y[i] = -1
    for i in up_idx:
        if i < n_days:
            y[i] = 1

    records_by_day: dict[int, list[ArticleDigestRecord]] = {}
    all_fit_records: list[ArticleDigestRecord] = []
    fit_end = 40
    for d in range(n_days):
        label = int(y[d])
        day_recs: list[ArticleDigestRecord] = []
        for _ in range(2):
            chosen_assets = [int(rng.choice([1, 2, 3, 4]))]
            if label == 1:
                kws = ["rally", "breakout", str(rng.choice(vocab_terms))]
                sent = float(rng.uniform(0.4, 0.9))
            elif label == -1:
                kws = ["selloff", "downgrade", str(rng.choice(vocab_terms))]
                sent = float(rng.uniform(-0.9, -0.4))
            else:
                kws = list(rng.choice(vocab_terms[:4], size=2, replace=False))
                sent = float(rng.uniform(-0.2, 0.2))
            rec = ArticleDigestRecord(
                day_idx=d,
                asset_ids=chosen_assets,
                keywords=kws,
                sentiment=sent,
            )
            day_recs.append(rec)
            if d < fit_end:
                all_fit_records.append(rec)
        records_by_day[d] = day_recs

    cfg = _tiny_cnn2_cfg()
    vocab = ClosedKeywordVocab.fit(all_fit_records, top_k=cfg.vocab_top_k)
    day_indices = np.arange(n_days, dtype=np.int64)
    markets = ["equity" if i % 2 == 0 else "crypto" for i in range(n_days)]
    ds = Cnn2VoteDataset(
        vocab=vocab,
        ordered_assets=assets,
        records_by_day=records_by_day,
        day_indices=day_indices,
        markets=markets,
        window_days=cfg.window_days,
    )
    inner = Inner(
        fit=np.arange(0, 40, dtype=np.int64),
        val=np.arange(40, 50, dtype=np.int64),
        cal=np.arange(50, 60, dtype=np.int64),
    )
    return ds, y, inner, cfg


def test_train_cnn2_one_and_seeds_sqrt_balanced_focal_directional() -> None:
    """train_cnn2_one and train_cnn2_seeds train cleanly on imbalanced ~83% flat Cnn2VoteDataset."""
    ds, y, inner, cfg = _make_imbalanced_cnn2_problem()
    ms = _tiny_ms(max_epochs=4, patience=3, seeds=2, batch_size=8)
    plan = DevicePlan("cpu", None, False, False)

    fitted = train_cnn2_one(
        lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=8,
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
    )
    assert isinstance(fitted, FittedStreaming)
    assert fitted.scaler is not None
    assert fitted.best_epoch >= 0
    assert len(fitted.history) >= 1
    assert np.all(np.isfinite(fitted.history))
    assert np.isfinite(fitted.temperature) and fitted.temperature > 0.0

    fits = train_cnn2_seeds(
        lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
        ds,
        y,
        inner,
        ms,
        plan,
        base_seed=10,
        batch_size=8,
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
    )
    assert len(fits) == 2
    assert all(isinstance(f, FittedStreaming) for f in fits)
    ens_probs = predict_streaming_ensemble(fits, ds, inner.cal, batch_size=8)
    assert ens_probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(ens_probs))
    np.testing.assert_allclose(ens_probs.sum(axis=1), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="unsupported class_weight_mode"):
        train_cnn2_one(
            lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
            ds,
            y,
            inner,
            ms,
            plan,
            seed=0,
            class_weight_mode="invalid_mode",
        )


def test_train_cnn2_fit_only_class_weights_no_val_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing val/cal labels must not change the class weights computed for training."""
    ds, y_base, inner, cfg = _make_imbalanced_cnn2_problem()
    ms = _tiny_ms(max_epochs=2, patience=2, seeds=1, batch_size=8)
    plan = DevicePlan("cpu", None, False, False)

    captured_inputs: list[np.ndarray] = []
    captured_weights: list[np.ndarray | None] = []
    orig_fn = _compute_class_weights

    def _spy(y_fit: np.ndarray, mode: str, num_classes: int = 3) -> np.ndarray | None:
        captured_inputs.append(np.asarray(y_fit, dtype=np.int64).copy())
        w = orig_fn(y_fit, mode, num_classes=num_classes)
        captured_weights.append(None if w is None else w.copy())
        return w

    monkeypatch.setattr(cnn2_mod, "_compute_class_weights", _spy)

    y_flipped_val = y_base.copy()
    y_flipped_val[inner.val] = -1
    y_flipped_val[inner.cal] = 1

    train_cnn2_one(
        lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
        ds,
        y_base,
        inner,
        ms,
        plan,
        seed=5,
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
    )
    train_cnn2_one(
        lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
        ds,
        y_flipped_val,
        inner,
        ms,
        plan,
        seed=5,
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
    )

    assert len(captured_inputs) == 2
    assert len(captured_weights) == 2
    np.testing.assert_array_equal(captured_inputs[0], y_base[inner.fit])
    np.testing.assert_array_equal(captured_inputs[1], y_base[inner.fit])
    assert captured_weights[0] is not None and captured_weights[1] is not None
    np.testing.assert_array_equal(captured_weights[0], captured_weights[1])


def test_cnn2_calibrated_probabilities_and_gradient_flow() -> None:
    """Predictions are finite, temperature-calibrated, and gradients flow cleanly through loss."""
    ds, y, inner, cfg = _make_imbalanced_cnn2_problem()
    ms = _tiny_ms(max_epochs=4, patience=3, seeds=1, batch_size=8, calibration="temperature")
    plan = DevicePlan("cpu", None, False, False)

    fitted = train_cnn2_one(
        lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=3,
        batch_size=8,
        class_weight_mode="sqrt_balanced",
        focal_gamma=1.5,
        directional_loss_weight=0.25,
    )
    logits = fitted.logits_for(ds, inner.cal, batch_size=8)
    probs = fitted.predict_for(ds, inner.cal, batch_size=8)
    expected_probs = apply_temperature(logits, fitted.temperature)

    assert logits.shape == (len(inner.cal), 3)
    assert probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(logits))
    assert np.all(np.isfinite(probs))
    assert np.all((probs > 0.0) & (probs < 1.0))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(probs, expected_probs, atol=1e-6)
    # Non-flat (down & up) probabilities must be strictly positive and finite.
    assert np.all(probs[:, 0] > 0.0) and np.all(probs[:, 2] > 0.0)

    # Verify clean gradient flow through VoteCnn2 + composite cnn1_vote_loss.
    model = VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0)
    batch = ds.get_batch(inner.fit[:16])
    y_cls = torch.as_tensor(y[inner.fit[:16]] + 1, dtype=torch.int64)
    cw_np = _compute_class_weights(y[inner.fit], "sqrt_balanced")
    assert cw_np is not None
    cw_t = torch.as_tensor(cw_np, dtype=torch.float32)

    out = model(batch["x"], batch["market_flag"])
    loss = cnn1_vote_loss(
        out,
        y_cls,
        class_weights=cw_t,
        directional_loss_weight=0.25,
        focal_gamma=1.5,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_train_cnn2_none_zero_reduces_to_standard_ce() -> None:
    """mode='none', focal_gamma=0.0, directional_loss_weight=0.0 matches standard CE."""
    ds, y, inner, cfg = _make_imbalanced_cnn2_problem()
    ms = _tiny_ms(max_epochs=3, patience=3, seeds=1, batch_size=8)
    plan = DevicePlan("cpu", None, False, False)

    fit_cnn2 = train_cnn2_one(
        lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=42,
        batch_size=8,
        class_weight_mode="none",
        focal_gamma=0.0,
        directional_loss_weight=0.0,
    )
    fit_std = train_streaming_one(
        lambda: VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=42,
        batch_size=8,
    )

    np.testing.assert_allclose(fit_cnn2.history, fit_std.history, atol=1e-6)
    assert fit_cnn2.best_epoch == fit_std.best_epoch
    assert np.isclose(fit_cnn2.temperature, fit_std.temperature, atol=1e-6)

    p_cnn2 = fit_cnn2.predict_for(ds, inner.cal, batch_size=8)
    p_std = fit_std.predict_for(ds, inner.cal, batch_size=8)
    np.testing.assert_allclose(p_cnn2, p_std, atol=1e-6)
