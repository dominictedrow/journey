"""Tests for EXP-026 continuous-return auxiliary heads on VoteCnn1, VoteCnn2, VoteTransformer."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn1Cfg, VoteCnn2Cfg, VoteTransformerCfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.votes.cnn1 import (
    Cnn1VoteDataset,
    VoteCnn1,
    masked_aux_huber_loss,
    train_cnn1_one,
)
from qt.models.votes.cnn2 import (
    CNN2_NUM_CHANNELS,
    ArticleDigestRecord,
    AssetMeta,
    ClosedKeywordVocab,
    Cnn2VoteDataset,
    VoteCnn2,
    train_cnn2_one,
)
from qt.models.votes.data import VotePanel, VoteTargets, load_market_cash_targets
from qt.models.votes.transformer import (
    DigestWordTokens,
    TransformerVoteDataset,
    VoteTransformer,
    train_transformer_one,
)


def _cpu_plan() -> DevicePlan:
    return DevicePlan("cpu", None, False, False)


def _tiny_ms() -> ModelSettings:
    return ModelSettings(
        kind="vote",
        lr=1e-3,
        weight_decay=1e-4,
        grad_clip=1.0,
        dropout=0.0,
        max_epochs=2,
        patience=2,
        min_delta=0.0,
        val_frac=0.15,
        cal_frac=0.10,
        batch_size=4,
        accum_steps=1,
        seeds=1,
        calibration="none",
        augmentation=AugmentCfg(bootstrap=False, mixup=False, mean_block=5, mixup_alpha=0.2),
        gpu=None,
        split="none",
        split_ratio=[1, 1],
        compile="off",
        checkpointing=False,
        fused_ce=False,
    )


def _make_panel(n_days: int = 20, n_assets: int = 4, n_fa: int = 3, n_fm: int = 2) -> VotePanel:
    rng = np.random.default_rng(123)
    start = datetime(2024, 1, 1, 23, 0, tzinfo=UTC)
    dates = np.array(
        [
            np.datetime64((start + timedelta(days=i)).replace(tzinfo=None), "ns")
            for i in range(n_days)
        ]
    )
    families = {
        **{f"af_{i}": "price" for i in range(n_fa)},
        **{f"mf_{i}": "macro" for i in range(n_fm)},
    }
    return VotePanel(
        dates=dates,
        asset_ids=np.arange(1, n_assets + 1, dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_fa)],
        market_features=[f"mf_{i}" for i in range(n_fm)],
        feature_families=families,
        raw_asset=rng.normal(size=(n_days, n_assets, n_fa)).astype(np.float32),
        adj_asset=rng.normal(size=(n_days, n_assets, n_fa)).astype(np.float32),
        raw_market=rng.normal(size=(n_days, n_fm)).astype(np.float32),
        adj_market=rng.normal(size=(n_days, n_fm)).astype(np.float32),
        news_meta=np.zeros((n_days, n_assets, 3), dtype=np.float32),
        asset_classes=["equity", "equity", "crypto", "crypto"][:n_assets],
    )


# ------------------------------------------------------------------ masked_aux_huber_loss
def test_masked_aux_huber_loss_variants() -> None:
    pred = torch.tensor([0.5, -1.2, 2.0, 0.3], dtype=torch.float32, requires_grad=True)

    # None target -> differentiable zero
    loss_none = masked_aux_huber_loss(pred, None)
    assert float(loss_none.item()) == 0.0
    assert loss_none.requires_grad

    # All-NaN target -> differentiable zero
    all_nan = torch.full((4,), float("nan"), dtype=torch.float32)
    loss_nan = masked_aux_huber_loss(pred, all_nan)
    assert float(loss_nan.item()) == 0.0
    assert loss_nan.requires_grad

    # Mixed-NaN target -> exact match on finite subset
    mixed = torch.tensor([0.2, float("nan"), -0.5, float("inf")], dtype=torch.float32)
    loss_mixed = masked_aux_huber_loss(pred, mixed, beta=0.5)
    expected_mixed = F.smooth_l1_loss(pred[[0, 2]], torch.tensor([0.2, -0.5]), beta=0.5)
    assert torch.allclose(loss_mixed, expected_mixed)

    # All-finite targets -> exact match
    finite = torch.tensor([0.1, -0.8, 1.5, 0.0], dtype=torch.float32)
    loss_fin = masked_aux_huber_loss(pred, finite, beta=1.0)
    expected_fin = F.smooth_l1_loss(pred, finite, beta=1.0)
    assert torch.allclose(loss_fin, expected_fin)
    loss_fin.backward()
    assert pred.grad is not None and torch.all(torch.isfinite(pred.grad))


# ------------------------------------------------------------------ VoteTargets & loader
def test_vote_targets_backward_compat_and_loader() -> None:
    # Default y_cont is None for backward compatibility
    t_legacy = VoteTargets(
        asofs=[],
        day_indices=np.zeros(0, dtype=np.int64),
        markets=[],
        decision=np.zeros(0, dtype="datetime64[D]"),
        known=np.zeros(0, dtype="datetime64[D]"),
        y=np.zeros(0, dtype=np.int64),
    )
    assert t_legacy.y_cont is None

    panel = _make_panel(n_days=10)
    d0 = datetime(2024, 1, 2, 23, 0, tzinfo=UTC)
    d1 = datetime(2024, 1, 3, 23, 0, tzinfo=UTC)
    d2 = datetime(2024, 1, 4, 23, 0, tzinfo=UTC)

    rows_by_sym = {
        "SPY": [
            (d0, d1, 1, 0.05, 0.01),  # 0.05 / (0.01 * sqrt(5)) = 2.2360679
            (d1, d2, -1, -0.50, 0.01),  # clipped to -4.0
            (d2, d2 + timedelta(days=1), 0, None, 0.01),  # NaN
        ],
        "BTC": [
            (d0, d1, 1, 0.07, 0.02),  # 0.07 / (0.02 * sqrt(7)) = 1.3228757
            (d1, d2, 0, 0.02, 0.0),  # sigma <= 0 -> NaN
        ],
    }

    class _FakeCursor:
        def __init__(self, rows: list[tuple]) -> None:
            self._rows = rows

        def fetchall(self) -> list[tuple]:
            return self._rows

    class _FakeConn:
        def execute(self, sql: str, params: tuple) -> _FakeCursor:
            sym = params[2]
            return _FakeCursor(rows_by_sym[sym])

    settings = SimpleNamespace(
        config=SimpleNamespace(
            labels=SimpleNamespace(
                market_labels={"equity": "SPY", "crypto": "BTC"},
                horizon={"equity": 5, "crypto": 7},
                version=1,
            )
        )
    )
    targets = load_market_cash_targets(_FakeConn(), settings, panel)  # type: ignore[arg-type]
    assert targets.y_cont is not None
    assert targets.y_cont.dtype == np.float32
    assert len(targets.y_cont) == 5

    # Sorted by (decision_at, market):
    # (d0, crypto), (d0, equity), (d1, crypto), (d1, equity), (d2, equity)
    assert targets.markets == ["crypto", "equity", "crypto", "equity", "equity"]
    assert np.isclose(targets.y_cont[0], 0.07 / (0.02 * np.sqrt(7.0)), atol=1e-5)
    assert np.isclose(targets.y_cont[1], 0.05 / (0.01 * np.sqrt(5.0)), atol=1e-5)
    assert np.isnan(targets.y_cont[2])
    assert np.isclose(targets.y_cont[3], -4.0, atol=1e-6)
    assert np.isnan(targets.y_cont[4])


# ------------------------------------------------------------------ Forward & Gradient tests
def test_vote_cnn1_aux_head_forward_and_gradients() -> None:
    cfg = VoteCnn1Cfg(
        channels=[8, 16],
        kernel=3,
        pool=2,
        spp_levels=[1, 2, 4],
        use_spp=False,
        window_days=8,
        micro_batch=4,
    )
    model = VoteCnn1(in_channels=3, cfg=cfg, dropout=0.0)
    x = torch.randn(3, 3, 6, 8)

    logits_only = model(x)
    assert isinstance(logits_only, torch.Tensor)
    assert logits_only.shape == (3, 3)

    out = model(x, return_aux=True)
    assert isinstance(out, tuple)
    logits, aux_pred = out
    assert logits.shape == (3, 3)
    assert aux_pred.shape == (3,)
    assert torch.allclose(logits, logits_only)

    # Batch size 1 preserves 1D (1,) shape for aux_pred
    _, aux_b1 = model(x[:1], return_aux=True)
    assert aux_b1.shape == (1,)

    # Backward through combined loss updates both aux_ret_head and trunk
    loss = F.cross_entropy(logits, torch.tensor([0, 1, 2])) + 0.35 * masked_aux_huber_loss(
        aux_pred, torch.tensor([1.0, -0.5, 0.25])
    )
    loss.backward()
    assert model.aux_ret_head.weight.grad is not None
    assert float(model.aux_ret_head.weight.grad.abs().sum()) > 0.0
    first_conv = model.conv_blocks[0][0]
    assert isinstance(first_conv, torch.nn.Conv2d)
    assert first_conv.weight.grad is not None
    assert float(first_conv.weight.grad.abs().sum()) > 0.0


def test_vote_cnn2_aux_head_forward_and_gradients() -> None:
    cfg = VoteCnn2Cfg(
        channels=[8, 16],
        kernel=3,
        pool=2,
        spp_levels=[1, 2, 4],
        use_spp=False,
        window_days=5,
        vocab_top_k=10,
        min_news_months=0.0,
        micro_batch=4,
    )
    model = VoteCnn2(in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.0)
    x = torch.randn(3, CNN2_NUM_CHANNELS, 6, 8)
    flag = torch.tensor([0.0, 1.0, 0.0])

    logits_only = model(x, flag)
    assert isinstance(logits_only, torch.Tensor)
    assert logits_only.shape == (3, 3)

    logits, aux_pred = model(x, flag, return_aux=True)
    assert logits.shape == (3, 3)
    assert aux_pred.shape == (3,)
    assert torch.allclose(logits, logits_only)

    _, aux_b1 = model(x[:1], flag[:1], return_aux=True)
    assert aux_b1.shape == (1,)

    loss = F.cross_entropy(logits, torch.tensor([0, 2, 1])) + 0.35 * masked_aux_huber_loss(
        aux_pred, torch.tensor([0.8, -1.1, 0.0])
    )
    loss.backward()
    assert model.aux_ret_head.weight.grad is not None
    assert float(model.aux_ret_head.weight.grad.abs().sum()) > 0.0
    assert model.blocks[0].conv.weight.grad is not None
    assert float(model.blocks[0].conv.weight.grad.abs().sum()) > 0.0


@pytest.mark.parametrize("separate_market_heads", [False, True])
def test_vote_transformer_aux_head_forward_and_gradients(separate_market_heads: bool) -> None:
    cfg = VoteTransformerCfg(
        d=16,
        heads=2,
        layers=1,
        conv_kernel=3,
        window_days=8,
        min_news_months=0.0,
        micro_batch=4,
        separate_market_heads=separate_market_heads,
    )
    model = VoteTransformer(
        n_num_features=5,
        vocab_size=12,
        n_events=4,
        n_sentiment_bins=5,
        cfg=cfg,
        dropout=0.0,
    )
    b, l_max = 4, 3
    kw_ids = torch.tensor(
        [[1, 2, 0], [3, 0, 0], [4, 5, 6], [0, 0, 0]], dtype=torch.int64
    )
    batch = {
        "x": torch.randn(b, 5, 2, 8),
        "keyword_ids": kw_ids,
        "event_ids": torch.zeros((b, l_max), dtype=torch.int64),
        "sentiment_ids": torch.zeros((b, l_max), dtype=torch.int64),
        "ticker_flags": torch.ones((b, l_max), dtype=torch.float32),
        "word_mask": torch.tensor(
            [[True, True, False], [True, False, False], [True, True, True], [False, False, False]]
        ),
        "market_flag": torch.tensor([0, 1, 0, 1], dtype=torch.int64),
    }

    logits_only = model(**batch)
    assert isinstance(logits_only, torch.Tensor)
    assert logits_only.shape == (b, 3)

    logits, aux_pred = model(**batch, return_aux=True)
    assert logits.shape == (b, 3)
    assert aux_pred.shape == (b,)
    assert torch.allclose(logits, logits_only)

    # Batch size 1 check
    b1 = {k: v[:1] for k, v in batch.items()}
    _, aux_b1 = model(**b1, return_aux=True)
    assert aux_b1.shape == (1,)

    loss = F.cross_entropy(logits, torch.tensor([0, 1, 2, 1])) + 0.35 * masked_aux_huber_loss(
        aux_pred, torch.tensor([0.5, -0.7, 1.2, -0.3])
    )
    loss.backward()
    assert model.num_conv.weight.grad is not None
    assert float(model.num_conv.weight.grad.abs().sum()) > 0.0
    if separate_market_heads:
        assert model.aux_ret_head is None
        assert model.equity_aux_head is not None and model.crypto_aux_head is not None
        assert model.equity_aux_head.weight.grad is not None
        assert model.crypto_aux_head.weight.grad is not None
        assert float(model.equity_aux_head.weight.grad.abs().sum()) > 0.0
        assert float(model.crypto_aux_head.weight.grad.abs().sum()) > 0.0
    else:
        assert model.aux_ret_head is not None
        assert model.aux_ret_head.weight.grad is not None
        assert float(model.aux_ret_head.weight.grad.abs().sum()) > 0.0


def test_vote_transformer_separate_aux_head_market_routing() -> None:
    cfg = VoteTransformerCfg(
        d=16,
        heads=2,
        layers=1,
        conv_kernel=3,
        window_days=8,
        min_news_months=0.0,
        micro_batch=4,
        separate_market_heads=True,
    )
    model = VoteTransformer(
        n_num_features=4, vocab_size=8, n_events=3, n_sentiment_bins=3, cfg=cfg, dropout=0.0
    )
    eq_batch = {
        "x": torch.randn(2, 4, 2, 8),
        "keyword_ids": torch.zeros((2, 0), dtype=torch.int64),
        "event_ids": torch.zeros((2, 0), dtype=torch.int64),
        "sentiment_ids": torch.zeros((2, 0), dtype=torch.int64),
        "ticker_flags": torch.zeros((2, 0), dtype=torch.float32),
        "word_mask": torch.zeros((2, 0), dtype=torch.bool),
        "market_flag": torch.tensor([0, 0], dtype=torch.int64),
    }
    _, aux_pred = model(**eq_batch, return_aux=True)
    masked_aux_huber_loss(aux_pred, torch.tensor([0.4, -0.2])).backward()
    assert model.equity_aux_head is not None and model.crypto_aux_head is not None
    assert model.equity_aux_head.weight.grad is not None
    assert float(model.equity_aux_head.weight.grad.abs().sum()) > 0.0
    crypto_grad = model.crypto_aux_head.weight.grad
    assert crypto_grad is None or float(crypto_grad.abs().sum()) == 0.0


# ------------------------------------------------------------------ End-to-end tiny fit tests
def test_train_cnn1_one_with_aux_loss() -> None:
    panel = _make_panel(n_days=20)
    day_indices = np.arange(4, 16, dtype=np.int64)
    markets = ["equity" if i % 2 == 0 else "crypto" for i in range(len(day_indices))]
    y = np.array([-1, 0, 1] * 4, dtype=np.int64)
    y_cont = np.array(
        [0.8, np.nan, -0.6, 1.1, -0.3, 0.2, 0.5, -1.0, np.nan, 0.4, -0.2, 0.9],
        dtype=np.float32,
    )

    cfg = VoteCnn1Cfg(
        channels=[8, 16],
        kernel=3,
        pool=2,
        spp_levels=[1, 2, 4],
        use_spp=False,
        window_days=4,
        micro_batch=4,
        row_mode="cross_section",
    )
    ds = Cnn1VoteDataset(
        panel,
        day_indices,
        markets,
        window_days=4,
        return_dict=True,
        row_mode="cross_section",
    )
    inner = Inner(fit=np.arange(0, 8), val=np.arange(8, 12), cal=np.array([], dtype=np.int64))

    fitted = train_cnn1_one(
        lambda: VoteCnn1(3, cfg, dropout=0.0),
        ds,
        y,
        inner,
        _tiny_ms(),
        _cpu_plan(),
        seed=7,
        batch_size=4,
        y_cont=y_cont,
        aux_ret_loss_weight=0.35,
    )
    assert len(fitted.history) == 2
    assert all(np.isfinite(fitted.history))
    probs = fitted.predict_for(ds, inner.val, batch_size=4)
    assert probs.shape == (4, 3) and np.all(np.isfinite(probs))

    # Strict state_dict round-trip
    reloaded = VoteCnn1(3, cfg, dropout=0.0)
    reloaded.load_state_dict(fitted.model.state_dict(), strict=True)


def test_train_cnn2_one_with_aux_loss() -> None:
    assets = [
        AssetMeta(asset_id=1, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
        AssetMeta(asset_id=2, ticker="BTC/USD", asset_class="crypto", gics_sector=None),
    ]
    records_by_day = {
        d: [
            ArticleDigestRecord(
                day_idx=d, asset_ids=[1, 2], keywords=["fed", "rates", "btc"], sentiment=0.3
            )
        ]
        for d in range(20)
    }
    vocab = ClosedKeywordVocab.fit([r for recs in records_by_day.values() for r in recs], top_k=10)
    day_indices = np.arange(4, 16, dtype=np.int64)
    markets = ["equity" if i % 2 == 0 else "crypto" for i in range(len(day_indices))]
    y = np.array([-1, 0, 1] * 4, dtype=np.int64)
    y_cont = np.array(
        [0.4, -0.5, np.nan, 0.9, -0.2, 0.1, 0.7, -0.8, np.nan, np.nan, 0.3, -0.4],
        dtype=np.float32,
    )

    cfg = VoteCnn2Cfg(
        channels=[8, 16],
        kernel=3,
        pool=2,
        spp_levels=[1, 2, 4],
        use_spp=False,
        window_days=4,
        vocab_top_k=10,
        min_news_months=0.0,
        micro_batch=4,
    )
    ds = Cnn2VoteDataset(vocab, assets, records_by_day, day_indices, markets, window_days=4)
    inner = Inner(fit=np.arange(0, 8), val=np.arange(8, 12), cal=np.array([], dtype=np.int64))

    fitted = train_cnn2_one(
        lambda: VoteCnn2(CNN2_NUM_CHANNELS, cfg, dropout=0.0),
        ds,
        y,
        inner,
        _tiny_ms(),
        _cpu_plan(),
        seed=11,
        batch_size=4,
        y_cont=y_cont,
        aux_ret_loss_weight=0.35,
    )
    assert len(fitted.history) == 2
    assert all(np.isfinite(fitted.history))
    probs = fitted.predict_for(ds, inner.val, batch_size=4)
    assert probs.shape == (4, 3) and np.all(np.isfinite(probs))

    reloaded = VoteCnn2(CNN2_NUM_CHANNELS, cfg, dropout=0.0)
    reloaded.load_state_dict(fitted.model.state_dict(), strict=True)


@pytest.mark.parametrize("separate_market_heads", [False, True])
def test_train_transformer_one_with_aux_loss(separate_market_heads: bool) -> None:
    panel = _make_panel(n_days=20)
    day_digests = {
        d: DigestWordTokens(
            keyword_ids=np.array([1, 2], dtype=np.int64),
            event_ids=np.array([0, 1], dtype=np.int64),
            sentiment_ids=np.array([1, 2], dtype=np.int64),
            ticker_flags=np.array([1.0, 0.0], dtype=np.float32),
        )
        for d in range(20)
    }
    day_indices = np.arange(4, 16, dtype=np.int64)
    markets = ["equity" if i % 2 == 0 else "crypto" for i in range(len(day_indices))]
    y = np.array([-1, 0, 1] * 4, dtype=np.int64)
    y_cont = np.array(
        [0.6, -0.4, 0.2, np.nan, -0.9, 0.5, 0.1, -0.3, np.nan, 0.8, -0.7, 0.3],
        dtype=np.float32,
    )

    cfg = VoteTransformerCfg(
        d=16,
        heads=2,
        layers=1,
        conv_kernel=3,
        window_days=4,
        min_news_months=0.0,
        micro_batch=4,
        separate_market_heads=separate_market_heads,
    )
    ds = TransformerVoteDataset(panel, day_digests, day_indices, markets, window_days=4)
    inner = Inner(fit=np.arange(0, 8), val=np.arange(8, 12), cal=np.array([], dtype=np.int64))

    fitted = train_transformer_one(
        lambda: VoteTransformer(
            n_num_features=ds.n_num_features,
            vocab_size=8,
            n_events=4,
            n_sentiment_bins=5,
            cfg=cfg,
            dropout=0.0,
        ),
        ds,
        y,
        inner,
        _tiny_ms(),
        _cpu_plan(),
        seed=13,
        batch_size=4,
        y_cont=y_cont,
        aux_ret_loss_weight=0.35,
    )
    assert len(fitted.history) == 2
    assert all(np.isfinite(fitted.history))
    probs = fitted.predict_for(ds, inner.val, batch_size=4)
    assert probs.shape == (4, 3) and np.all(np.isfinite(probs))

    reloaded = VoteTransformer(
        n_num_features=ds.n_num_features,
        vocab_size=8,
        n_events=4,
        n_sentiment_bins=5,
        cfg=cfg,
        dropout=0.0,
    )
    reloaded.load_state_dict(fitted.model.state_dict(), strict=True)
