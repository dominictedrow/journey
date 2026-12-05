"""Tests for Phase 9b Transformer vote model (doc 09 §4.1, D-083)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from qt.common.config import VoteTransformerCfg, load
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import StreamingScaler, train_streaming_one
from qt.models.votes.data import VotePanel
from qt.models.votes.transformer import (
    DigestWordTokens,
    TransformerVoteDataset,
    VoteTransformer,
)


def _make_panel(
    *,
    n_days: int = 40,
    n_assets: int = 5,
    n_asset_features: int = 4,
    n_market_features: int = 3,
    seed: int = 0,
) -> VotePanel:
    rng = np.random.default_rng(seed)
    t0 = datetime(2025, 1, 1, 23, 0, tzinfo=UTC)
    dates = np.array(
        [np.datetime64((t0 + timedelta(days=i)).replace(tzinfo=None), "ns") for i in range(n_days)]
    )
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_assets, n_asset_features)).astype(np.float32)
    adj_asset = raw_asset + rng.normal(0.0, 0.1, size=raw_asset.shape).astype(np.float32)
    raw_market = rng.normal(0.0, 1.0, size=(n_days, n_market_features)).astype(np.float32)
    adj_market = raw_market + rng.normal(0.0, 0.1, size=raw_market.shape).astype(np.float32)
    # Inject some NaNs to verify NaN preservation prior to StreamingScaler.
    raw_asset[0, :, 0] = np.nan
    adj_asset[0, :, 0] = np.nan
    raw_market[1, 1] = np.nan
    news_meta = np.zeros((n_days, n_assets, 3), dtype=np.float32)
    return VotePanel(
        dates=dates,
        asset_ids=np.arange(1, n_assets + 1, dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_asset_features)],
        market_features=[f"mf_{i}" for i in range(n_market_features)],
        feature_families={},
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
    )


def _make_digest(
    length: int,
    *,
    vocab_size: int = 64,
    n_events: int = 8,
    n_sent: int = 5,
    seed: int = 0,
) -> DigestWordTokens:
    if length == 0:
        return DigestWordTokens.empty()
    rng = np.random.default_rng(seed)
    return DigestWordTokens(
        keyword_ids=rng.integers(1, vocab_size, size=length, dtype=np.int64),
        event_ids=rng.integers(0, n_events, size=length, dtype=np.int64),
        sentiment_ids=rng.integers(0, n_sent, size=length, dtype=np.int64),
        ticker_flags=rng.integers(0, 2, size=length).astype(np.float32),
    )


def _tiny_cfg(*, attn_residuals: bool = False, activation: str = "gelu") -> VoteTransformerCfg:
    return VoteTransformerCfg(
        window_days=16,
        layers=2,
        heads=4,
        d=32,
        activation=activation,  # type: ignore[arg-type]
        conv_kernel=5,
        attn_residuals=attn_residuals,
        min_news_months=0,
        micro_batch=8,
    )


@pytest.mark.parametrize("attn_residuals", [False, True])
def test_variable_length_digests_no_truncation_and_padding_mask_invariance(
    attn_residuals: bool,
) -> None:
    panel = _make_panel(n_days=20, n_assets=6, n_asset_features=4, n_market_features=3, seed=1)
    digests = {
        5: _make_digest(0, seed=10),
        10: _make_digest(50, seed=11),
        15: _make_digest(200, seed=12),
    }
    ds = TransformerVoteDataset(
        panel,
        digests,
        day_indices=[5, 10, 15],
        markets=["equity", "crypto", "equity"],
        window_days=16,
    )
    # Compact numeric feature count: Fm + Fa (never A * Fa)
    assert ds.n_num_features == 3 + 4
    batch = ds.get_batch(np.array([0, 1, 2]))

    # All 200 word tokens preserved (no top-K truncation)
    assert batch["x"].shape == (3, 7, 2, 16)
    assert batch["keyword_ids"].shape == (3, 200)
    assert batch["event_ids"].shape == (3, 200)
    assert batch["sentiment_ids"].shape == (3, 200)
    assert batch["ticker_flags"].shape == (3, 200)
    assert batch["word_mask"].shape == (3, 200)
    assert batch["market_flag"].tolist() == [0, 1, 0]
    assert batch["word_mask"].sum(dim=1).tolist() == [0, 50, 200]
    np.testing.assert_array_equal(batch["keyword_ids"][2].numpy(), digests[15].keyword_ids)
    # Left-padding NaNs on day 5 (window=16 > 6 days) stay intact before StreamingScaler
    assert torch.isnan(batch["x"][0]).any()

    # Replace NaNs as StreamingScaler would before feeding the model
    batch["x"] = torch.nan_to_num(batch["x"], nan=0.0)

    cfg = _tiny_cfg(attn_residuals=attn_residuals)
    torch.manual_seed(42)
    model = VoteTransformer(
        n_num_features=ds.n_num_features,
        vocab_size=64,
        n_events=8,
        n_sentiment_bins=5,
        cfg=cfg,
        dropout=0.0,
    )
    model.eval()

    with torch.no_grad():
        logits_orig = model(**batch)
    assert logits_orig.shape == (3, 3)
    assert torch.isfinite(logits_orig).all()

    # Mutate ONLY padded positions (where word_mask == False): outputs must be identical.
    mutated = {k: v.clone() for k, v in batch.items()}
    pad = ~mutated["word_mask"]
    mutated["keyword_ids"][pad] = 37
    mutated["event_ids"][pad] = 5
    mutated["sentiment_ids"][pad] = 3
    mutated["ticker_flags"][pad] = 1.0
    with torch.no_grad():
        logits_pad_mut = model(**mutated)
    torch.testing.assert_close(logits_orig, logits_pad_mut, atol=1e-6, rtol=1e-6)

    # Mutate REAL word tokens on row 1 (50 words): row 1 logits must change, row 0/2 unchanged.
    real_mut = {k: v.clone() for k, v in batch.items()}
    real_mut["keyword_ids"][1, :50] = (real_mut["keyword_ids"][1, :50] % 63) + 1
    with torch.no_grad():
        logits_real_mut = model(**real_mut)
    assert not torch.allclose(logits_orig[1], logits_real_mut[1], atol=1e-5)
    torch.testing.assert_close(logits_orig[0], logits_real_mut[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(logits_orig[2], logits_real_mut[2], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("attn_residuals", [False, True])
def test_all_zero_word_batch_forward_and_backward(attn_residuals: bool) -> None:
    panel = _make_panel(n_days=20, seed=2)
    # Sequence form of day_digests where all days have 0 words
    digests = [DigestWordTokens.empty() for _ in range(panel.n_days)]
    ds = TransformerVoteDataset(
        panel,
        digests,
        day_indices=[10, 12, 15, 18],
        markets=["equity", "crypto", "equity", "crypto"],
        window_days=16,
    )
    batch = ds.get_batch(np.array([0, 1, 2, 3]))
    assert batch["keyword_ids"].shape == (4, 0)
    assert batch["word_mask"].shape == (4, 0)
    batch["x"] = torch.nan_to_num(batch["x"], nan=0.0)

    cfg = _tiny_cfg(attn_residuals=attn_residuals)
    model = VoteTransformer(
        n_num_features=ds.n_num_features,
        vocab_size=32,
        n_events=6,
        n_sentiment_bins=5,
        cfg=cfg,
        dropout=0.1,
    )
    logits = model(**batch)
    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()

    loss = logits.pow(2).mean()
    loss.backward()
    assert model.num_conv.weight.grad is not None
    assert model.cls_token.grad is not None
    assert model.head.weight.grad is not None
    if attn_residuals:
        assert model.attn_res_gates is not None
        assert all(g.query.grad is not None for g in model.attn_res_gates)


@pytest.mark.parametrize("attn_residuals", [False, True])
def test_attn_residuals_modes_forward_and_backward(attn_residuals: bool) -> None:
    panel = _make_panel(n_days=25, seed=3)
    digests = {i: _make_digest((i % 4) * 7, seed=100 + i) for i in range(25)}
    ds = TransformerVoteDataset(
        panel,
        digests,
        day_indices=[16, 17, 18, 19],
        markets=["equity", "crypto", "equity", "crypto"],
        window_days=16,
    )
    batch = ds.get_batch(np.array([0, 1, 2, 3]))
    batch["x"] = torch.nan_to_num(batch["x"], nan=0.0)

    cfg = _tiny_cfg(attn_residuals=attn_residuals)
    model = VoteTransformer(
        n_num_features=ds.n_num_features,
        vocab_size=64,
        n_events=8,
        n_sentiment_bins=5,
        cfg=cfg,
        dropout=0.1,
    )
    assert (model.attn_res_gates is not None) == attn_residuals
    logits = model(**batch)
    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 1]))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"


def test_gelu_ffn_kaiming_init_and_default_attn_init() -> None:
    cfg = load().config.models.votes.transformer
    assert cfg.layers == 8 and cfg.heads == 4 and cfg.d == 256
    assert cfg.activation == "gelu" and not cfg.attn_residuals

    torch.manual_seed(0)
    model = VoteTransformer(
        n_num_features=12,
        vocab_size=128,
        n_events=8,
        n_sentiment_bins=5,
        cfg=cfg,
        dropout=0.1,
    )
    assert len(model.blocks) == 8

    expected_w1_std = math.sqrt(2.0 / cfg.d)
    expected_w2_std = math.sqrt(2.0 / (4 * cfg.d))
    attn_bound = 1.0 / math.sqrt(cfg.d)

    for blk in model.blocks:
        assert blk.ffn.activation == "gelu"
        assert blk.ffn.w1.weight.shape == (4 * cfg.d, cfg.d)
        assert blk.ffn.w2.weight.shape == (cfg.d, 4 * cfg.d)
        # Zero FFN biases
        torch.testing.assert_close(blk.ffn.w1.bias, torch.zeros_like(blk.ffn.w1.bias))
        torch.testing.assert_close(blk.ffn.w2.bias, torch.zeros_like(blk.ffn.w2.bias))
        # Kaiming normal weight std within tight tolerance for 256 x 1024 matrices
        assert abs(float(blk.ffn.w1.weight.detach().std()) - expected_w1_std) < 0.005
        assert abs(float(blk.ffn.w2.weight.detach().std()) - expected_w2_std) < 0.003
        # PyTorch default uniform init on QKV and output attention projections
        assert float(blk.qkv.weight.detach().abs().max()) <= attn_bound + 1e-6
        assert float(blk.proj.weight.detach().abs().max()) <= attn_bound + 1e-6


def _run_streaming_smoke(device_plan: DevicePlan) -> None:
    panel = _make_panel(n_days=36, n_assets=4, n_asset_features=3, n_market_features=2, seed=9)
    # Mix 0-word, medium, and large-word days
    digests = {
        i: _make_digest(0 if i % 5 == 0 else (12 + (i % 3) * 15), vocab_size=48, seed=200 + i)
        for i in range(panel.n_days)
    }
    day_indices = np.repeat(np.arange(6, 36), 2)  # 60 rows (30 days x 2 markets)
    markets = ["equity", "crypto"] * 30
    rng = np.random.default_rng(77)
    y = rng.choice([-1, 0, 1], size=len(day_indices)).astype(np.int64)

    ds = TransformerVoteDataset(panel, digests, day_indices, markets, window_days=16)
    inner = Inner(fit=np.arange(0, 36), val=np.arange(36, 48), cal=np.arange(48, 60))
    cfg = _tiny_cfg(attn_residuals=False)
    ms = load().config.models.for_slot("transformer").model_copy(
        update={"max_epochs": 2, "patience": 2, "batch_size": 8, "accum_steps": 1, "lr": 1e-3}
    )

    fitted = train_streaming_one(
        lambda: VoteTransformer(
            n_num_features=ds.n_num_features,
            vocab_size=48,
            n_events=8,
            n_sentiment_bins=5,
            cfg=cfg,
            dropout=0.1,
        ),
        ds,
        y,
        inner,
        ms,
        device_plan,
        seed=0,
        batch_size=8,
        use_scaler=True,
    )
    assert isinstance(fitted.scaler, StreamingScaler)
    assert len(fitted.history) >= 1 and all(np.isfinite(fitted.history))
    probs = fitted.predict_for(ds, inner.cal, batch_size=8)
    assert probs.shape == (12, 3)
    assert np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_dataset_rejects_out_of_range_day_indices() -> None:
    panel = _make_panel(n_days=10, seed=4)
    with pytest.raises(ValueError, match="day_indices"):
        TransformerVoteDataset(panel, {}, day_indices=[-1, 2], markets=["equity", "crypto"])
    with pytest.raises(ValueError, match="day_indices"):
        TransformerVoteDataset(panel, {}, day_indices=[0, 10], markets=["equity", "crypto"])


def test_train_streaming_one_cpu() -> None:
    _run_streaming_smoke(DevicePlan(device="cpu", autocast=None, fused_adamw=False, compile=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_train_streaming_one_cuda() -> None:
    _run_streaming_smoke(
        DevicePlan(device="cuda:0", autocast="bfloat16", fused_adamw=True, compile=False)
    )
