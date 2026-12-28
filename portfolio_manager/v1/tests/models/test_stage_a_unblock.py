"""Unit tests for Stage A (crypto archive, digest backfill, vote_transformer & vote_cnn2)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from qt.common.config import VoteCnn2Cfg, VoteTransformerCfg
from qt.models.llm.infer import CRYPTO_ARCHIVE, allowed_sources
from qt.models.llm.job import _partition_ids_for_gpus
from qt.models.votes.cnn2 import (
    ArticleDigestRecord,
    AssetMeta,
    ClosedKeywordVocab,
    Cnn2VoteDataset,
    VoteCnn2,
    _SpatialLayerNorm,
    order_cnn2_assets,
)
from qt.models.votes.data import VotePanel
from qt.models.votes.job import (
    _build_transformer_day_digests,
    _fit_transformer_keyword_vocab,
    _RawDigestRow,
)
from qt.models.votes.transformer import TransformerVoteDataset


def _make_tiny_panel(tmp_path: Path, n_days: int = 10) -> VotePanel:
    dates = np.array(
        [np.datetime64("2024-01-01") + np.timedelta64(i, "D") for i in range(n_days)],
        dtype="datetime64[ns]",
    )
    raw_asset = np.ones((n_days, 2, 3), dtype=np.float32)
    # Mark Sat/Sun (indices 5, 6: Jan 6, Jan 7 2024) as NaN for equity asset 0.
    raw_asset[5:7, 0, :] = np.nan
    adj_asset = raw_asset.copy()
    raw_market = np.ones((n_days, 2), dtype=np.float32)
    adj_market = raw_market.copy()
    news_meta = np.zeros((n_days, 2, 3), dtype=np.float32)

    np.save(tmp_path / "raw_asset.npy", raw_asset)
    np.save(tmp_path / "adj_asset.npy", adj_asset)
    np.save(tmp_path / "raw_market.npy", raw_market)
    np.save(tmp_path / "adj_market.npy", adj_market)
    np.save(tmp_path / "news_meta.npy", news_meta)

    return VotePanel(
        dates=dates,
        asset_ids=[10, 20],
        asset_features=["f1", "f2", "f3"],
        market_features=["m1", "m2"],
        feature_families={
            "f1": "price",
            "f2": "price",
            "f3": "price",
            "m1": "macro",
            "m2": "macro",
        },
        raw_asset=np.load(tmp_path / "raw_asset.npy", mmap_mode="r"),
        adj_asset=np.load(tmp_path / "adj_asset.npy", mmap_mode="r"),
        raw_market=np.load(tmp_path / "raw_market.npy", mmap_mode="r"),
        adj_market=np.load(tmp_path / "adj_market.npy", mmap_mode="r"),
        news_meta=np.load(tmp_path / "news_meta.npy", mmap_mode="r"),
        asset_classes=["equity", "crypto"],
    )


def test_allowed_sources_includes_crypto_archive() -> None:
    from qt.common import config

    settings = config.load()
    wl = allowed_sources(settings)
    assert CRYPTO_ARCHIVE in wl
    assert "edgar_8k" in wl


def test_partition_ids_for_gpus_asymmetric_split() -> None:
    ids = list(range(100))
    shards = _partition_ids_for_gpus(ids, [0, 1])
    assert len(shards) == 2
    assert shards[0][0] == 0 and len(shards[0][1]) == 62
    assert shards[1][0] == 1 and len(shards[1][1]) == 38
    assert shards[0][1] + shards[1][1] == ids


def test_transformer_vocab_min_df_and_max_vocab() -> None:
    t0 = datetime(2024, 1, 2, 12, 0, tzinfo=UTC)
    rows = [
        _RawDigestRow(t0, 1, ("AAPL",), ("common", "mid", "hapax1"), 0.2, "earnings"),
        _RawDigestRow(t0, 1, ("AAPL",), ("common", "mid", "hapax2"), 0.1, "earnings"),
        _RawDigestRow(t0, 2, ("MSFT",), ("common",), -0.1, "other"),
        _RawDigestRow(t0, 9, ("NVDA",), ("future_leak", "future_leak"), 0.5, "other"),
    ]
    vocab = _fit_transformer_keyword_vocab(rows, {1, 2}, min_df=2, max_vocab=1)
    assert vocab == {"common": 1}
    assert "future_leak" not in vocab

    # Fallback when nothing meets min_df
    vocab_fb = _fit_transformer_keyword_vocab(rows, {1, 2}, min_df=10, max_vocab=2)
    assert list(vocab_fb.keys()) == ["common", "mid"]


def test_transformer_weekend_rollover_and_length_bucketing(tmp_path: Path) -> None:
    panel = _make_tiny_panel(tmp_path, n_days=10)
    eq_sessions = panel.equity_session_indices()
    # Sat (5) and Sun (6) should not be in equity sessions; Mon (7) is.
    assert 5 not in eq_sessions and 6 not in eq_sessions and 7 in eq_sessions

    t_sat = datetime(2024, 1, 6, 14, 0, tzinfo=UTC)
    t_sun = datetime(2024, 1, 7, 14, 0, tzinfo=UTC)
    raw = [
        _RawDigestRow(t_sat, 5, ("BTC/USD",), tuple(["k1"] * 10), 0.5, "other"),
        _RawDigestRow(t_sun, 6, ("AAPL",), tuple(["k2"] * 70), -0.4, "earnings"),
    ]
    kw_to_id = {"k1": 1, "k2": 2}
    events = ["earnings", "other"]

    day_digests = _build_transformer_day_digests(raw, kw_to_id, events, 5)
    eq_digests = _build_transformer_day_digests(
        raw, kw_to_id, events, 5, roll_to_sessions=eq_sessions
    )

    # Crypto keeps Sat/Sun on days 5 and 6; equity rolls both onto Mon day 7 (80 tokens total).
    assert len(day_digests[5]) == 10
    assert len(day_digests[6]) == 70
    assert 5 not in eq_digests and 6 not in eq_digests
    assert len(eq_digests[7]) == 80

    # Cap at 64 and bucket to multiples of 32 -> Monday equity batch truncates to 64.
    ds = TransformerVoteDataset(
        panel,
        day_digests,
        day_indices=[7, 5],
        markets=["equity", "crypto"],
        window_days=4,
        equity_day_digests=eq_digests,
        max_digest_tokens=64,
        digest_len_bucket=32,
    )
    batch_eq = ds.get_batch(np.array([0]))
    assert batch_eq["keyword_ids"].shape == (1, 64)
    assert int(batch_eq["word_mask"].sum().item()) == 64

    # Crypto day 5 has 10 tokens -> padded up to bucket 32.
    batch_cr = ds.get_batch(np.array([1]))
    assert batch_cr["keyword_ids"].shape == (1, 32)
    assert int(batch_cr["word_mask"].sum().item()) == 10


def test_cnn2_filters_non_tradable_and_uses_groupnorm_and_sparse_preindex() -> None:
    metas = [
        AssetMeta(1, "AAPL", "equity", "Tech"),
        AssetMeta(2, "^VIX", "index", None),
        AssetMeta(3, "CL=F", "future", None),
        AssetMeta(4, "EURUSD", "fx", None),
        AssetMeta(5, "SPY", "etf", None),
        AssetMeta(6, "BTC/USD", "crypto", None),
    ]
    ordered = order_cnn2_assets(metas, include_crypto_rows=True)
    assert [a.ticker for a in ordered] == ["AAPL", "SPY", "BTC/USD"]

    recs = [
        ArticleDigestRecord(
            day_idx=2, asset_ids=[1], keywords=["beat", "beat", "guide"], sentiment=0.6
        ),
        ArticleDigestRecord(day_idx=2, asset_ids=[1], keywords=["beat"], sentiment=-0.8),
        ArticleDigestRecord(day_idx=3, asset_ids=[6], keywords=["guide"], sentiment=0.4),
    ]
    vocab = ClosedKeywordVocab.fit(recs, top_k=10, y=np.array([1, -1, 1]))
    ds = Cnn2VoteDataset(
        vocab=vocab,
        ordered_assets=ordered,
        records_by_day={2: recs[:2], 3: recs[2:]},
        day_indices=[3],
        markets=["equity"],
        window_days=2,
        decay_half_life=2.0,
    )
    batch = ds.get_batch(np.array([0]))
    grid = batch["x"][0].numpy()
    b_col = vocab.term_to_idx["beat"]
    # AAPL is row 0; two articles on day 2 with "beat"
    assert np.isclose(grid[0, 0, b_col], 2.0)
    assert np.isclose(grid[1, 0, b_col], 0.6 - 0.8)
    assert np.isclose(grid[3, 0, b_col], 0.8)
    assert np.isclose(grid[4, 0, b_col], 2.0 * (0.5 ** (1.0 / 2.0)))

    norm = _SpatialLayerNorm(8)
    assert isinstance(norm.norm, torch.nn.GroupNorm)
    cfg = VoteCnn2Cfg(
        window_days=2,
        channels=[8, 16],
        kernel=3,
        pool=2,
        activation="gelu",
        init="xavier_normal",
        spp_levels=[1, 2],
        use_spp=True,
        vocab_top_k=10,
        include_crypto_rows=True,
        min_news_months=0,
        micro_batch=2,
    )
    model = VoteCnn2(in_channels=5, cfg=cfg, dropout=0.0)
    logits = model(batch["x"], batch["market_flag"])
    assert logits.shape == (1, 3)


def test_vote_transformer_cfg_defaults() -> None:
    cfg = VoteTransformerCfg(
        window_days=16,
        layers=2,
        heads=2,
        d=32,
        conv_kernel=3,
        min_news_months=0,
        micro_batch=4,
    )
    assert cfg.max_digest_tokens == 512
    assert cfg.digest_len_bucket == 64
    assert cfg.vocab_min_df == 5
    assert cfg.vocab_max_size == 2000
