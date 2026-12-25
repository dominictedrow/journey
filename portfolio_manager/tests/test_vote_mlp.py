"""Tests for Phase 9a MLP vote model and streaming dataset."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from qt.common.config import AugmentCfg, ModelSettings, VoteMlpCfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import StreamingScaler, train_streaming_one
from qt.models.votes.data import VotePanel, export_vote_panel, open_vote_panel
from qt.models.votes.mlp import MlpVoteDataset, VoteMlp


def _make_cfg(**overrides: object) -> VoteMlpCfg:
    base: dict[str, object] = {
        "window_days": 5,
        "hidden": 32,
        "layers": 6,
        "activation": "tanh",
        "init": "xavier_normal",
        "skip_connections": False,
        "micro_batch": 8,
    }
    base.update(overrides)
    return VoteMlpCfg(**base)  # type: ignore[arg-type]


def _make_model_settings(**overrides: object) -> ModelSettings:
    base: dict[str, object] = {
        "kind": "vote",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "dropout": 0.1,
        "max_epochs": 3,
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
    return ModelSettings(**base)  # type: ignore[arg-type]


def _make_panel(
    n_days: int = 20,
    n_assets: int = 3,
    n_af: int = 4,
    n_mf: int = 2,
    seed: int = 0,
    panel_dir: Path | None = None,
) -> VotePanel:
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 2, 21, 0, tzinfo=UTC)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    asset_ids = np.arange(1, n_assets + 1, dtype=np.int64)
    asset_features = [f"af_{i}" for i in range(n_af)]
    market_features = [f"mf_{i}" for i in range(n_mf)]
    families = {f: "returns" for f in asset_features + market_features}

    raw_asset = rng.normal(size=(n_days, n_assets, n_af)).astype(np.float32)
    adj_asset = (raw_asset + 0.1).astype(np.float32)
    raw_market = rng.normal(size=(n_days, n_mf)).astype(np.float32)
    adj_market = (raw_market - 0.05).astype(np.float32)
    news_meta = rng.uniform(0.0, 1.0, size=(n_days, n_assets, 3)).astype(np.float32)

    if panel_dir is not None:
        export_vote_panel(
            panel_dir,
            dates=dates,
            asset_ids=asset_ids,
            asset_features=asset_features,
            market_features=market_features,
            feature_families=families,
            raw_asset=raw_asset,
            adj_asset=adj_asset,
            raw_market=raw_market,
            adj_market=adj_market,
            news_meta=news_meta,
        )
        return open_vote_panel(panel_dir)

    np_dates = np.array(
        [np.datetime64(d.replace(tzinfo=None), "ns") for d in dates], dtype="datetime64[ns]"
    )
    return VotePanel(
        dates=np_dates,
        asset_ids=asset_ids,
        asset_features=asset_features,
        market_features=market_features,
        feature_families=families,
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
    )


@pytest.mark.parametrize("batch_size", [1, 4, 16])
@pytest.mark.parametrize("activation", ["tanh", "relu", "gelu"])
@pytest.mark.parametrize("init", ["xavier_normal", "kaiming_normal"])
def test_vote_mlp_output_shape(batch_size: int, activation: str, init: str) -> None:
    cfg = _make_cfg(hidden=32, layers=6, activation=activation, init=init)
    model = VoteMlp(in_dim=48, cfg=cfg, dropout=0.1)
    assert len(model.blocks) == 6
    x = torch.randn(batch_size, 48)
    logits = model(x)
    assert logits.shape == (batch_size, 3)
    assert torch.isfinite(logits).all()


def test_vote_mlp_no_skip_connections_vs_skip_true() -> None:
    cfg_no_skip = _make_cfg(hidden=16, layers=6, skip_connections=False)
    cfg_skip = _make_cfg(hidden=16, layers=6, skip_connections=True)

    torch.manual_seed(42)
    m_no_skip = VoteMlp(in_dim=20, cfg=cfg_no_skip, dropout=0.0).eval()
    torch.manual_seed(42)
    m_skip = VoteMlp(in_dim=20, cfg=cfg_skip, dropout=0.0).eval()

    x = torch.randn(4, 20)
    with torch.no_grad():
        assert not torch.allclose(m_no_skip(x), m_skip(x))

    # Zero out hidden blocks: without skips the signal is completely killed to 0;
    # with skips, h passes through unchanged to the output head.
    for model in (m_no_skip, m_skip):
        with torch.no_grad():
            for block in model.blocks:
                for p in block.parameters():
                    p.zero_()
            nn.init.ones_(model.head.weight)
            nn.init.zeros_(model.head.bias)

    with torch.no_grad():
        out_no_skip = m_no_skip(x)
        out_skip = m_skip(x)

    assert torch.allclose(out_no_skip, torch.zeros_like(out_no_skip))
    assert not torch.allclose(out_skip, torch.zeros_like(out_skip))


def test_vote_mlp_xavier_normal_init() -> None:
    torch.manual_seed(123)
    in_dim, hidden = 512, 512
    cfg = _make_cfg(hidden=hidden, layers=6, activation="tanh", init="xavier_normal")
    model = VoteMlp(in_dim=in_dim, cfg=cfg, dropout=0.0)

    # All linear biases must be initialized to zero.
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(linear_layers) == 1 + cfg.layers + 1
    for layer in linear_layers:
        assert torch.equal(layer.bias, torch.zeros_like(layer.bias))

    # Hidden/input weights follow Xavier-normal with gain = calculate_gain("tanh") = 5/3.
    gain = nn.init.calculate_gain("tanh")
    expected_std = gain * math.sqrt(2.0 / (hidden + hidden))
    for block in model.blocks:
        w = block[0].weight
        emp_std = float(w.std().item())
        assert abs(emp_std - expected_std) / expected_std < 0.05

    # Output head uses gain = 1.0. Average empirical variance over multiple seeds for tight check.
    expected_head_var = 2.0 / (hidden + 3)
    vars_head = []
    for s in range(20):
        torch.manual_seed(1000 + s)
        m = VoteMlp(in_dim=32, cfg=cfg, dropout=0.0)
        vars_head.append(float(m.head.weight.var(unbiased=False).item()))
    mean_var = float(np.mean(vars_head))
    assert abs(mean_var - expected_head_var) / expected_head_var < 0.08


def test_mlp_dataset_windowing_left_pad_and_market_flag(tmp_path: Path) -> None:
    panel = _make_panel(n_days=10, n_assets=2, n_af=3, n_mf=2, seed=7, panel_dir=tmp_path)
    # Inject a NaN into raw_asset to verify NaNs stay intact for StreamingScaler.
    raw_with_nan = np.array(panel.raw_asset, copy=True)
    raw_with_nan[5, 0, 1] = np.nan
    panel.raw_asset = raw_with_nan

    w = 5
    day_indices = [1, 5, 5]
    markets = ["equity", "equity", "crypto"]
    ds = MlpVoteDataset(panel, day_indices=day_indices, markets=markets, window_days=w)

    expected_dim = w * (2 * 2 * 3 + 2 * 2 + 2 * 3) + 1
    assert ds.in_dim == expected_dim
    assert len(ds) == 3

    batch = ds.get_batch(np.array([0, 1, 2]))
    assert isinstance(batch, torch.Tensor)
    assert batch.dtype == torch.float32
    assert batch.device.type == "cpu"
    assert batch.shape == (3, expected_dim)

    # Market flag is the final scalar feature: 0.0 for equity, 1.0 for crypto.
    assert batch[0, -1].item() == 0.0
    assert batch[1, -1].item() == 0.0
    assert batch[2, -1].item() == 1.0

    # Rows 1 and 2 share day_idx=5 so all non-flag features are identical.
    assert torch.equal(
        torch.nan_to_num(batch[1, :-1], nan=-999.0),
        torch.nan_to_num(batch[2, :-1], nan=-999.0),
    )

    # Row 1 (day_idx=5, full 5-day window [1..5]) preserves the injected NaN at day=5 (offset 4).
    n_asset = w * 2 * 3
    row1_ra = batch[1, :n_asset].numpy().reshape(w, 2, 3)
    assert np.isnan(row1_ra[4, 0, 1])
    assert np.allclose(
        row1_ra[0],
        panel.raw_asset[1],
        equal_nan=True,
    )

    # Row 0 (day_idx=1 < w - 1) must be left-padded with 3 NaN days and 2 real days [0, 1].
    row0_ra = batch[0, :n_asset].numpy().reshape(w, 2, 3)
    assert np.isnan(row0_ra[:3]).all()
    assert np.allclose(row0_ra[3:], panel.raw_asset[:2])

    # StreamingScaler ignores NaNs during fit and maps NaN -> 0.0 during transform.
    scaler = StreamingScaler.fit_batches(ds, np.array([0, 1, 2]), batch_size=2)
    scaled = scaler.transform_tensor(batch)
    assert torch.isfinite(scaled).all()
    assert scaled[0, 0].item() == 0.0  # padded NaN becomes 0.0 after standardization


def test_mlp_dataset_validation_errors() -> None:
    panel = _make_panel(n_days=6, n_assets=2, n_af=2, n_mf=1)
    with pytest.raises(ValueError, match="unknown market"):
        MlpVoteDataset(panel, [2], ["forex"], window_days=3)
    with pytest.raises(ValueError, match="equal length"):
        MlpVoteDataset(panel, [1, 2], ["equity"], window_days=3)
    with pytest.raises(ValueError, match="window_days"):
        MlpVoteDataset(panel, [1], ["equity"], window_days=0)
    with pytest.raises(ValueError, match="day_indices"):
        MlpVoteDataset(panel, [-1], ["equity"], window_days=3)
    with pytest.raises(ValueError, match="day_indices"):
        MlpVoteDataset(panel, [6], ["equity"], window_days=3)


def _run_end_to_end_training(plan: DevicePlan, tmp_path: Path) -> None:
    panel = _make_panel(n_days=30, n_assets=3, n_af=4, n_mf=2, seed=11, panel_dir=tmp_path)
    rng = np.random.default_rng(11)
    day_indices = np.repeat(np.arange(5, 29), 2)
    markets = ["equity", "crypto"] * 24
    y = rng.choice([-1, 0, 1], size=len(day_indices)).astype(np.int64)

    ds = MlpVoteDataset(panel, day_indices=day_indices, markets=markets, window_days=5)
    cfg = _make_cfg(hidden=32, layers=6, micro_batch=8)
    ms = _make_model_settings(max_epochs=3, batch_size=8)
    inner = Inner(
        fit=np.arange(0, 32, dtype=np.int64),
        val=np.arange(32, 40, dtype=np.int64),
        cal=np.arange(40, 48, dtype=np.int64),
    )

    fitted = train_streaming_one(
        lambda: VoteMlp(ds.in_dim, cfg, dropout=ms.dropout),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=cfg.micro_batch,
    )

    assert fitted.best_epoch >= 0
    assert len(fitted.history) >= 1
    assert all(math.isfinite(v) for v in fitted.history)
    assert fitted.scaler is not None

    probs = fitted.predict_for(ds, inner.cal, batch_size=cfg.micro_batch)
    assert probs.shape == (len(inner.cal), 3)
    assert np.isfinite(probs).all()
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_train_streaming_one_cpu(tmp_path: Path) -> None:
    plan = DevicePlan("cpu", None, False, False)
    _run_end_to_end_training(plan, tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_train_streaming_one_cuda(tmp_path: Path) -> None:
    plan = DevicePlan("cuda:0", "bfloat16", False, True)
    _run_end_to_end_training(plan, tmp_path)
