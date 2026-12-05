"""Unit tests for Phase 9b CNN #2 vote model (src/qt/models/votes/cnn2.py)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn2Cfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import train_streaming_one
from qt.models.votes.cnn2 import (
    ArticleDigestRecord,
    AssetMeta,
    ClosedKeywordVocab,
    Cnn2VoteDataset,
    VoteCnn2,
    order_cnn2_assets,
)


def _make_cfg(**overrides: object) -> VoteCnn2Cfg:
    base: dict[str, object] = {
        "window_days": 5,
        "channels": [8, 16, 32, 64],
        "kernel": 3,
        "pool": 2,
        "activation": "gelu",
        "init": "xavier_normal",
        "spp_levels": [1, 2, 4],
        "use_spp": True,
        "vocab_top_k": 32,
        "include_crypto_rows": True,
        "min_news_months": 6,
        "micro_batch": 8,
    }
    base.update(overrides)
    return VoteCnn2Cfg(**base)  # type: ignore[arg-type]


def _make_model_settings(**overrides: object) -> ModelSettings:
    base: dict[str, object] = {
        "kind": "vote",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "dropout": 0.1,
        "max_epochs": 3,
        "patience": 2,
        "min_delta": 0.0,
        "val_frac": 0.15,
        "cal_frac": 0.10,
        "batch_size": 4,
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


def test_order_cnn2_assets_sector_sorted_with_crypto_block() -> None:
    assets = [
        AssetMeta(asset_id=1, ticker="ETH/USD", asset_class="crypto", gics_sector=None),
        AssetMeta(asset_id=2, ticker="MSFT", asset_class="equity", gics_sector="Tech"),
        AssetMeta(asset_id=3, ticker="XOM", asset_class="equity", gics_sector="Energy"),
        AssetMeta(asset_id=4, ticker="BTC/USD", asset_class="crypto", gics_sector=None),
        AssetMeta(asset_id=5, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
        AssetMeta(asset_id=6, ticker="UNKN", asset_class="equity", gics_sector=None),
    ]

    with_crypto = order_cnn2_assets(assets, include_crypto_rows=True)
    assert [a.ticker for a in with_crypto] == [
        "XOM",
        "AAPL",
        "MSFT",
        "UNKN",
        "BTC/USD",
        "ETH/USD",
    ]

    without_crypto = order_cnn2_assets(assets, include_crypto_rows=False)
    assert [a.ticker for a in without_crypto] == ["XOM", "AAPL", "MSFT", "UNKN"]


def test_five_channel_math_and_rolling_window_pit() -> None:
    assets = order_cnn2_assets(
        [
            AssetMeta(asset_id=10, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=20, ticker="BTC/USD", asset_class="crypto", gics_sector=None),
        ],
        include_crypto_rows=True,
    )
    # Train docs used to fit vocab
    train_recs = [
        ArticleDigestRecord(
            day_idx=1, asset_ids=[10], keywords=["earnings", "beat"], sentiment=0.5
        ),
        ArticleDigestRecord(
            day_idx=2, asset_ids=[10], keywords=["earnings", "tariff"], sentiment=-0.2
        ),
        ArticleDigestRecord(day_idx=3, asset_ids=[20], keywords=["etf_inflow"], sentiment=0.8),
    ]
    vocab = ClosedKeywordVocab.fit(train_recs, top_k=10)
    col_earn = vocab.term_to_idx["earnings"]
    col_beat = vocab.term_to_idx["beat"]
    col_etf = vocab.term_to_idx["etf_inflow"]

    # Rolling window for day_idx=10 with window_days=5 covers days [6, 7, 8, 9, 10]
    records_by_day: dict[int, list[ArticleDigestRecord]] = {
        # Too old (day 5 < 6): must be excluded
        5: [ArticleDigestRecord(day_idx=5, asset_ids=[10], keywords=["earnings"], sentiment=0.9)],
        # Day 8 (age = 2): mentions AAPL (duplicate asset_id), "earnings" twice out of 4 kws
        8: [
            ArticleDigestRecord(
                day_idx=8,
                asset_ids=[10, 10],
                keywords=["earnings", "earnings", "beat", "oov_word"],
                sentiment=-0.6,
            )
        ],
        # Day 10 (age = 0 days): mentions AAPL + BTC
        10: [
            ArticleDigestRecord(day_idx=10, asset_ids=[10], keywords=["earnings"], sentiment=0.4),
            ArticleDigestRecord(
                day_idx=10, asset_ids=[20], keywords=["etf_inflow"], sentiment=0.75
            ),
        ],
        # Future day 11 (> 10): MUST be excluded
        11: [
            ArticleDigestRecord(day_idx=11, asset_ids=[10], keywords=["earnings"], sentiment=1.0),
            ArticleDigestRecord(
                day_idx=11, asset_ids=[20], keywords=["etf_inflow"], sentiment=-1.0
            ),
        ],
    }

    half_life = 2.0
    ds = Cnn2VoteDataset(
        vocab=vocab,
        ordered_assets=assets,
        records_by_day=records_by_day,
        day_indices=[10, 10],
        markets=["equity", "crypto"],
        window_days=5,
        decay_half_life=half_life,
    )

    batch = ds.get_batch(np.array([0, 1]))
    x = batch["x"].numpy()
    flags = batch["market_flag"].numpy()

    assert x.shape == (2, 5, 2, len(vocab.terms))
    assert np.allclose(flags, [0.0, 1.0])

    # Check AAPL (row 0), "earnings" (col_earn):
    # - Day 8: count=1, sent=-0.6, tf=2/4=0.5, abs_sent=0.6, recency=0.5**(2/2)=0.5
    # - Day 10: count=1, sent=+0.4, tf=1/1=1.0, abs_sent=0.4, recency=0.5**(0/2)=1.0
    idf_earn = float(vocab.idf[col_earn])
    assert math.isclose(x[0, 0, 0, col_earn], 2.0, rel_tol=1e-6)
    assert math.isclose(x[0, 1, 0, col_earn], -0.6 + 0.4, rel_tol=1e-6)
    assert math.isclose(x[0, 2, 0, col_earn], (0.5 + 1.0) * idf_earn, rel_tol=1e-6)
    assert math.isclose(x[0, 3, 0, col_earn], 0.6, rel_tol=1e-6)
    assert math.isclose(x[0, 4, 0, col_earn], 0.5 + 1.0, rel_tol=1e-6)

    # Check AAPL (row 0), "beat" (col_beat): only day 8 (tf=1/4)
    idf_beat = float(vocab.idf[col_beat])
    assert math.isclose(x[0, 0, 0, col_beat], 1.0, rel_tol=1e-6)
    assert math.isclose(x[0, 1, 0, col_beat], -0.6, rel_tol=1e-6)
    assert math.isclose(x[0, 2, 0, col_beat], 0.25 * idf_beat, rel_tol=1e-6)
    assert math.isclose(x[0, 3, 0, col_beat], 0.6, rel_tol=1e-6)
    assert math.isclose(x[0, 4, 0, col_beat], 0.5, rel_tol=1e-6)

    # Check BTC/USD (row 1), "etf_inflow" (col_etf): only day 10 (day 11 future excluded)
    idf_etf = float(vocab.idf[col_etf])
    assert math.isclose(x[0, 0, 1, col_etf], 1.0, rel_tol=1e-6)
    assert math.isclose(x[0, 1, 1, col_etf], 0.75, rel_tol=1e-6)
    assert math.isclose(x[0, 2, 1, col_etf], 1.0 * idf_etf, rel_tol=1e-6)
    assert math.isclose(x[0, 3, 1, col_etf], 0.75, rel_tol=1e-6)
    assert math.isclose(x[0, 4, 1, col_etf], 1.0, rel_tol=1e-6)


def test_vocab_pit_leak_test_chi2_and_save_load(tmp_path: Path) -> None:
    # Train-fold articles contain "signal_up", "signal_down", "noise"
    train_records = [
        ArticleDigestRecord(
            day_idx=1, asset_ids=[1], keywords=["signal_up", "noise"], sentiment=0.7
        ),
        ArticleDigestRecord(
            day_idx=2, asset_ids=[1], keywords=["signal_up", "noise"], sentiment=0.6
        ),
        ArticleDigestRecord(day_idx=3, asset_ids=[1], keywords=["signal_up"], sentiment=0.8),
        ArticleDigestRecord(
            day_idx=4, asset_ids=[1], keywords=["signal_down", "noise"], sentiment=-0.7
        ),
        ArticleDigestRecord(
            day_idx=5, asset_ids=[1], keywords=["signal_down", "noise"], sentiment=-0.6
        ),
        ArticleDigestRecord(day_idx=6, asset_ids=[1], keywords=["signal_down"], sentiment=-0.8),
    ]
    train_y = np.array([1, 1, 1, -1, -1, -1])

    # Val/test-only article contains an unseen future keyword
    val_records_by_day = {
        20: [
            ArticleDigestRecord(
                day_idx=20,
                asset_ids=[1],
                keywords=["val_only_future_kw", "signal_up"],
                sentiment=0.5,
            )
        ]
    }

    # Fit strictly on train fold (top_k=2, chi2): selects signal_up & signal_down over noise
    vocab = ClosedKeywordVocab.fit(train_records, top_k=2, y=train_y)
    assert set(vocab.terms) == {"signal_up", "signal_down"}
    assert "val_only_future_kw" not in vocab.term_to_idx
    assert "noise" not in vocab.term_to_idx
    assert vocab.idf.dtype == np.float32

    # Save / load roundtrip
    vocab_path = tmp_path / "vocab" / "cnn2_vocab.json"
    vocab.save(vocab_path)
    loaded = ClosedKeywordVocab.load(vocab_path)
    assert loaded.terms == vocab.terms
    assert loaded.term_to_idx == vocab.term_to_idx
    assert loaded.idf.dtype == np.float32
    assert np.allclose(loaded.idf, vocab.idf)

    # Transform on val day: unseen val_only_future_kw is ignored cleanly, signal_up is counted
    assets = [AssetMeta(asset_id=1, ticker="AAPL", asset_class="equity", gics_sector="Tech")]
    ds = Cnn2VoteDataset(
        vocab=loaded,
        ordered_assets=assets,
        records_by_day=val_records_by_day,
        day_indices=[20],
        markets=["equity"],
    )
    batch = ds.get_batch(np.array([0]))
    x = batch["x"].numpy()
    assert x.shape == (1, 5, 1, 2)
    col_up = loaded.term_to_idx["signal_up"]
    col_down = loaded.term_to_idx["signal_down"]
    assert x[0, 0, 0, col_up] == 1.0
    assert x[0, 0, 0, col_down] == 0.0


@pytest.mark.parametrize("use_spp", [True, False])
@pytest.mark.parametrize("init_mode", ["xavier_normal", "kaiming_normal"])
def test_vote_cnn2_forward_backward_and_market_conditioning(
    use_spp: bool,
    init_mode: str,
) -> None:
    torch.manual_seed(42)
    cfg = _make_cfg(use_spp=use_spp, init=init_mode)
    model = VoteCnn2(in_channels=5, cfg=cfg, dropout=0.1)

    # Verify biases zero-initialized
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)) and m.bias is not None:
            assert torch.allclose(m.bias, torch.zeros_like(m.bias))

    # Normal spatial size + tiny spatial size (ensures safe pooling without zero-dim collapse)
    for h, w in [(12, 16), (2, 3)]:
        x = torch.randn(4, 5, h, w)
        flags = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
        logits = model(x, flags)
        assert logits.shape == (4, 3)
        assert torch.isfinite(logits).all()

        loss = logits.sum()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        model.zero_grad()

    # Market-flag conditioning: same x with equity (0.0) vs crypto (1.0) produces different logits
    model.eval()
    x_same = torch.randn(2, 5, 8, 10)
    x_same[1] = x_same[0]
    with torch.no_grad():
        out = model(x_same, torch.tensor([0.0, 1.0], dtype=torch.float32))
    assert not torch.allclose(out[0], out[1], atol=1e-7)


def test_train_streaming_one_cpu_and_optional_cuda(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    assets = order_cnn2_assets(
        [
            AssetMeta(asset_id=1, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=2, ticker="XOM", asset_class="equity", gics_sector="Energy"),
            AssetMeta(asset_id=3, ticker="BTC/USD", asset_class="crypto", gics_sector=None),
        ],
        include_crypto_rows=True,
    )
    keywords_pool = ["earnings", "fed", "tariff", "etf", "guidance", "halving"]
    records_by_day: dict[int, list[ArticleDigestRecord]] = {}
    all_train_recs: list[ArticleDigestRecord] = []

    for d in range(30):
        day_recs = [
            ArticleDigestRecord(
                day_idx=d,
                asset_ids=[int(rng.choice([1, 2, 3]))],
                keywords=list(rng.choice(keywords_pool, size=2, replace=True)),
                sentiment=float(rng.uniform(-1.0, 1.0)),
            )
            for _ in range(3)
        ]
        records_by_day[d] = day_recs
        if d < 18:
            all_train_recs.extend(day_recs)

    vocab = ClosedKeywordVocab.fit(all_train_recs, top_k=6)

    day_indices = np.repeat(np.arange(5, 29), 2)
    markets = ["equity", "crypto"] * (len(day_indices) // 2)
    y = rng.choice([-1, 0, 1], size=len(day_indices)).astype(np.int64)

    ds = Cnn2VoteDataset(
        vocab=vocab,
        ordered_assets=assets,
        records_by_day=records_by_day,
        day_indices=day_indices,
        markets=markets,
        window_days=5,
    )

    inner = Inner(
        fit=np.arange(0, 32, dtype=np.int64),
        val=np.arange(32, 40, dtype=np.int64),
        cal=np.arange(40, len(day_indices), dtype=np.int64),
    )
    cfg = _make_cfg(channels=[8, 16, 16, 32], spp_levels=[1, 2])
    ms = _make_model_settings(max_epochs=2, batch_size=8)

    plans = [DevicePlan("cpu", None, False, False)]
    if torch.cuda.is_available():
        plans.append(DevicePlan("cuda:0", "bfloat16", False, True))

    for idx_plan, plan in enumerate(plans):
        fitted = train_streaming_one(
            build_model=lambda: VoteCnn2(in_channels=5, cfg=cfg, dropout=ms.dropout),
            dataset=ds,
            y=y,
            inner=inner,
            ms=ms,
            plan=plan,
            seed=100 + idx_plan,
            batch_size=ms.batch_size,
            use_scaler=True,
        )
        assert len(fitted.history) >= 1
        assert all(math.isfinite(v) for v in fitted.history)
        assert fitted.scaler is not None

        probs = fitted.predict_for(ds, inner.cal, batch_size=ms.batch_size)
        assert probs.shape == (len(inner.cal), 3)
        assert np.all(np.isfinite(probs))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

        out_dir = tmp_path / f"ckpt_{idx_plan}"
        fitted.save(out_dir)
        assert (out_dir / "weights.pt").exists()
        assert (out_dir / "scaler.npz").exists()
        assert (out_dir / "calibration.json").exists()
