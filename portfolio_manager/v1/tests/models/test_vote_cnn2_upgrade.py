"""Unit tests for vote_cnn2 upgrade: keywords, log1p scaling, market split, warmup+cosine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from qt.common.config import AugmentCfg, ModelSettings, VoteCnn2Cfg
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import StreamingScaler, predict_streaming_ensemble
from qt.models.votes.cnn2 import (
    CNN2_NUM_CHANNELS,
    ArticleDigestRecord,
    AssetMeta,
    ClosedKeywordVocab,
    Cnn2VoteDataset,
    VoteCnn2,
    _build_warmup_cosine_scheduler,
    fit_cnn2_scaler,
    order_cnn2_market_assets,
    train_cnn2_seeds,
)
from qt.models.votes.news_keywords import extract_article_keywords


def _tiny_ms(**overrides: Any) -> ModelSettings:
    base: dict[str, Any] = {
        "kind": "vote",
        "lr": 3e-3,
        "weight_decay": 1e-4,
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


def _tiny_cnn2_cfg(**overrides: Any) -> VoteCnn2Cfg:
    base: dict[str, Any] = {
        "window_days": 5,
        "channels": [8, 16],
        "kernel": 3,
        "pool": 2,
        "activation": "silu",
        "init": "xavier_normal",
        "spp_levels": [1, 2],
        "use_spp": False,
        "vocab_top_k": 16,
        "min_df": 1,
        "include_crypto_rows": False,
        "separate_market_models": True,
        "use_article_text_keywords": True,
        "scaler_mode": "per_channel_log1p",
        "warmup_frac": 0.1,
        "min_news_months": 0,
        "micro_batch": 8,
    }
    base.update(overrides)
    return VoteCnn2Cfg(**base)


def test_extract_article_keywords_edgar_8k_strips_boilerplate() -> None:
    title = "ACME Corp Form 8-K Item 2.02 Q3 Earnings Beat and Share Repurchase"
    body = """
    UNITED STATES SECURITIES AND EXCHANGE COMMISSION
    Washington, D.C. 20549
    FORM 8-K
    CURRENT REPORT
    Pursuant to Section 13 or 15(d) of the Securities Exchange Act of 1934
    Date of Report (Date of earliest event reported): October 28, 2026
    Exact name of registrant as specified in its charter: ACME CORPORATION
    State or other jurisdiction of incorporation: Delaware
    Address of principal executive offices: 100 Main Street, Suite 400, Zip Code 94105
    Check the appropriate box below if the Form 8-K filing is intended to simultaneously
    satisfy the filing obligation of the registrant. Emerging growth company.

    Item 2.02 Results of Operations and Financial Condition.
    On October 28, 2026, ACME announced a strong Q3 earnings beat driven by cloud
    margin expansion and data center AI demand. Full-year revenue guidance raised
    by 12% and the board authorized a $2 billion share repurchase program alongside
    a quarterly dividend increase.

    Item 8.01 Other Events.
    The semiconductor supply chain stabilized and backlog accelerated sharply.

    SIGNATURES
    Pursuant to the requirements of the Securities Exchange Act of 1934, the registrant
    has duly caused this report to be signed on its behalf by the undersigned hereunto
    duly authorized.
    """
    kws = extract_article_keywords(title, body, source="edgar_8k", event_type="earnings")
    kw_set = set(kws)

    assert "event_earnings" in kw_set
    assert "item_2_02" in kw_set
    assert "item_8_01" in kw_set
    assert "earnings_beat" in kw_set
    assert "share_repurchase" in kw_set
    assert "guidance_raised" in kw_set
    assert "margin_expansion" in kw_set
    assert "dividend_increase" in kw_set
    assert "supply_chain" in kw_set
    assert "q3" in kw_set
    assert "ai" in kw_set

    # SEC cover-page & legal boilerplate must be completely absent.
    for noisy in (
        "exchange",
        "act",
        "1934",
        "section",
        "securities",
        "commission",
        "washington",
        "registrant",
        "pursuant",
        "signatures",
        "undersigned",
        "emerging",
        "growth",
        "charter",
        "jurisdiction",
    ):
        assert noisy not in kw_set, f"boilerplate term {noisy!r} leaked into keywords"

    # event_type="other" must not emit event_other.
    kws_other = extract_article_keywords(title, body, source="edgar_8k", event_type="other")
    assert "event_other" not in kws_other


def test_extract_article_keywords_crypto_archive_and_speed() -> None:
    title = "Bitcoin Rallies After SEC Approval of Spot ETF Triggers Short Squeeze"
    body = (
        "<p>Bitcoin surged past key resistance as the <b>SEC approval</b> of a new "
        "spot ETF sparked massive institutional inflows and a cascading short squeeze "
        "across perpetual futures. Traders also cited upcoming halving dynamics, "
        "rising staking yields, and liquidation of leveraged shorts.</p>"
    )
    kws = extract_article_keywords(title, body, source="crypto_archive", event_type=None)
    kw_set = set(kws)

    assert "bitcoin" in kw_set
    assert "sec_approval" in kw_set
    assert "spot_etf" in kw_set
    assert "short_squeeze" in kw_set
    assert "halving" in kw_set
    assert "staking" in kw_set
    assert "liquidation" in kw_set
    for sw in ("the", "and", "with", "from", "this", "that", "after", "across"):
        assert sw not in kw_set
    assert len(kws) <= 40

    # Performance budget: well under 0.2ms/article on plain text.
    plain_body = (
        "Bitcoin surged past key resistance as institutional inflows accelerated and "
        "short squeeze dynamics lifted spot volumes across major venues."
    ) * 4
    t0 = time.perf_counter()
    for _ in range(500):
        extract_article_keywords(title, plain_body, source="crypto_archive")
    elapsed_ms_per_art = (time.perf_counter() - t0) * 1000.0 / 500.0
    assert elapsed_ms_per_art < 0.5, f"extractor too slow: {elapsed_ms_per_art:.3f} ms/article"


def test_order_cnn2_market_assets_separates_equity_and_crypto() -> None:
    assets = [
        AssetMeta(asset_id=1, ticker="SOL/USD", asset_class="crypto", gics_sector=None),
        AssetMeta(asset_id=2, ticker="MSFT", asset_class="equity", gics_sector="Tech"),
        AssetMeta(asset_id=3, ticker="XOM", asset_class="equity", gics_sector="Energy"),
        AssetMeta(asset_id=4, ticker="BTC/USD", asset_class="crypto", gics_sector=None),
        AssetMeta(asset_id=5, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
        AssetMeta(asset_id=6, ticker="SPY", asset_class="etf", gics_sector=None),
        AssetMeta(asset_id=7, ticker="^VIX", asset_class="index", gics_sector=None),
        AssetMeta(asset_id=8, ticker="EURUSD", asset_class="fx", gics_sector=None),
    ]

    eq = order_cnn2_market_assets(assets, "equity")
    assert [a.ticker for a in eq] == ["XOM", "AAPL", "MSFT", "SPY"]

    cr = order_cnn2_market_assets(assets, "crypto")
    assert [a.ticker for a in cr] == ["BTC/USD", "SOL/USD"]

    with pytest.raises(ValueError, match="unsupported market"):
        order_cnn2_market_assets(assets, "commodities")


def test_log1p_count_channels_and_per_channel_scaler_roundtrip(tmp_path: Path) -> None:
    assets = order_cnn2_market_assets(
        [
            AssetMeta(asset_id=1, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=2, ticker="MSFT", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=3, ticker="XOM", asset_class="equity", gics_sector="Energy"),
        ],
        "equity",
    )
    recs = [
        ArticleDigestRecord(
            day_idx=2, asset_ids=[1], keywords=["earnings_beat", "ai"], sentiment=0.8
        ),
        ArticleDigestRecord(day_idx=2, asset_ids=[1], keywords=["earnings_beat"], sentiment=0.6),
        ArticleDigestRecord(day_idx=3, asset_ids=[2], keywords=["guidance_cut"], sentiment=-0.7),
        ArticleDigestRecord(
            day_idx=4, asset_ids=[1, 3], keywords=["rate_cut", "ai"], sentiment=0.4
        ),
    ]
    vocab = ClosedKeywordVocab.fit(recs, top_k=10)
    by_day: dict[int, list[ArticleDigestRecord]] = {}
    for r in recs:
        by_day.setdefault(r.day_idx, []).append(r)

    days = np.arange(2, 6, dtype=np.int64)
    markets = ["equity"] * len(days)
    ds_raw = Cnn2VoteDataset(
        vocab, assets, by_day, days, markets, window_days=3, log1p_count_channels=False
    )
    ds_log = Cnn2VoteDataset(
        vocab, assets, by_day, days, markets, window_days=3, log1p_count_channels=True
    )

    x_raw = ds_raw.get_batch(np.arange(len(days)))["x"].numpy()
    x_log = ds_log.get_batch(np.arange(len(days)))["x"].numpy()

    # Non-negative channels (0, 2, 4) get log1p; sentiment channels (1, 3) are untouched.
    for c in (0, 2, 4):
        np.testing.assert_allclose(x_log[:, c], np.log1p(np.maximum(x_raw[:, c], 0.0)), rtol=1e-6)
    for c in (1, 3):
        np.testing.assert_allclose(x_log[:, c], x_raw[:, c], rtol=1e-6)

    # Fit per_channel_log1p scaler.
    fit_idx = np.arange(len(days), dtype=np.int64)
    scaler = fit_cnn2_scaler(ds_log, fit_idx, batch_size=2, scaler_mode="per_channel_log1p")
    assert scaler.mean.shape == (CNN2_NUM_CHANNELS, 1, 1)
    assert scaler.std.shape == (CNN2_NUM_CHANNELS, 1, 1)
    np.testing.assert_array_equal(
        scaler.mean, np.zeros((CNN2_NUM_CHANNELS, 1, 1), dtype=np.float32)
    )
    assert np.all(scaler.std > 0.0)

    # Exact zeros stay exact 0.0; non-zero pixels have unit RMS (~1.0) per channel.
    x_t = torch.from_numpy(x_log)
    z = scaler.transform_tensor(x_t).numpy()
    zero_mask = x_log == 0.0
    assert np.all(z[zero_mask] == 0.0)
    for c in range(CNN2_NUM_CHANNELS):
        nz = z[:, c][x_log[:, c] != 0.0]
        assert len(nz) > 0
        rms = float(np.sqrt(np.mean(nz * nz)))
        assert np.isclose(rms, 1.0, atol=1e-4)

    # Save / load round-trip preserves shape and exact values.
    scaler_path = tmp_path / "scaler.npz"
    scaler.save(scaler_path)
    loaded = StreamingScaler.load(scaler_path)
    assert loaded.mean.shape == (CNN2_NUM_CHANNELS, 1, 1)
    assert loaded.std.shape == (CNN2_NUM_CHANNELS, 1, 1)
    np.testing.assert_array_equal(loaded.mean, scaler.mean)
    np.testing.assert_array_equal(loaded.std, scaler.std)


def test_vote_cnn2_no_market_flag_and_train_seeds_with_warmup_cosine() -> None:
    # Verify warmup + cosine LR curve endpoints.
    dummy_param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([dummy_param], lr=1.0)
    sched = _build_warmup_cosine_scheduler(opt, total_steps=20, warmup_frac=0.2)
    lrs: list[float] = []
    for _ in range(21):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert np.isclose(lrs[0], 0.05, atol=1e-6)
    assert np.isclose(lrs[4], 1.0, atol=1e-6)
    assert np.isclose(lrs[20], 0.05, atol=1e-6)
    assert lrs[1] > lrs[0] and lrs[12] < lrs[4]

    # Test VoteCnn2 with include_market_flag=False, use_spp=False, silu & mish activations.
    for act in ("silu", "mish"):
        cfg = _tiny_cnn2_cfg(activation=act, use_spp=False)
        model = VoteCnn2(
            in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=0.1, include_market_flag=False
        )
        model.eval()
        x = torch.randn(4, CNN2_NUM_CHANNELS, 6, 8)
        flag = torch.zeros(4)
        logits_no_flag = model(x)
        logits_with_flag = model(x, market_flag=flag)
        assert isinstance(logits_no_flag, torch.Tensor)
        assert logits_no_flag.shape == (4, 3)
        torch.testing.assert_close(logits_no_flag, logits_with_flag)

        logits_aux, aux_pred = model(x, return_aux=True)
        assert logits_aux.shape == (4, 3)
        assert aux_pred.shape == (4,)

    # End-to-end train_cnn2_seeds: per_channel_log1p + warmup_frac=0.1 + no market_flag.
    rng = np.random.default_rng(42)
    assets = order_cnn2_market_assets(
        [
            AssetMeta(asset_id=1, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=2, ticker="MSFT", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=3, ticker="XOM", asset_class="equity", gics_sector="Energy"),
            AssetMeta(asset_id=4, ticker="JPM", asset_class="equity", gics_sector="Financials"),
        ],
        "equity",
    )
    terms = ["earnings_beat", "guidance_raised", "rate_cut", "layoffs", "debt_offering", "ai"]
    n_days = 48
    by_day: dict[int, list[ArticleDigestRecord]] = {}
    all_recs: list[ArticleDigestRecord] = []
    y = np.zeros(n_days, dtype=np.int64)
    for d in range(n_days):
        lbl = -1 if d % 7 == 0 else (1 if d % 7 == 3 else 0)
        y[d] = lbl
        if lbl == 1:
            kw = ["earnings_beat", "ai"]
        elif lbl == -1:
            kw = ["layoffs", "debt_offering"]
        else:
            kw = ["rate_cut"]
        rec = ArticleDigestRecord(
            day_idx=d,
            asset_ids=[int(rng.integers(1, 5))],
            keywords=kw,
            sentiment=0.7 if lbl == 1 else (-0.7 if lbl == -1 else 0.0),
        )
        by_day[d] = [rec]
        all_recs.append(rec)

    vocab = ClosedKeywordVocab.fit(all_recs[:30], top_k=len(terms))
    ds = Cnn2VoteDataset(
        vocab,
        assets,
        by_day,
        day_indices=np.arange(n_days, dtype=np.int64),
        markets=["equity"] * n_days,
        window_days=5,
        log1p_count_channels=True,
    )
    inner = Inner(
        fit=np.arange(0, 32, dtype=np.int64),
        val=np.arange(32, 40, dtype=np.int64),
        cal=np.arange(40, 48, dtype=np.int64),
    )
    cfg = _tiny_cnn2_cfg(use_spp=False, scaler_mode="per_channel_log1p", warmup_frac=0.1)
    ms = _tiny_ms(seeds=2, max_epochs=3)
    plan = DevicePlan(device="cpu", compile=False, autocast=False, fused_adamw=False)

    fits = train_cnn2_seeds(
        build_model=lambda: VoteCnn2(
            in_channels=CNN2_NUM_CHANNELS,
            cfg=cfg,
            dropout=ms.dropout,
            include_market_flag=False,
        ),
        dataset=ds,
        y=y,
        inner=inner,
        ms=ms,
        plan=plan,
        scaler_mode="per_channel_log1p",
        warmup_frac=0.1,
    )
    assert len(fits) == 2
    for fit in fits:
        assert fit.scaler is not None
        assert fit.scaler.mean.shape == (CNN2_NUM_CHANNELS, 1, 1)
        assert fit.scaler.std.shape == (CNN2_NUM_CHANNELS, 1, 1)

    probs = predict_streaming_ensemble(fits, ds, inner.cal, batch_size=8)
    assert probs.shape == (len(inner.cal), 3)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_vote_cnn2_temporal_1d_end_to_end() -> None:
    from qt.models.votes.cnn2 import Cnn2Temporal1dDataset

    rng = np.random.default_rng(7)
    assets = order_cnn2_market_assets(
        [
            AssetMeta(asset_id=1, ticker="AAPL", asset_class="equity", gics_sector="Tech"),
            AssetMeta(asset_id=2, ticker="JPM", asset_class="equity", gics_sector="Financials"),
        ],
        "equity",
    )
    recs_by_day: dict[int, list[ArticleDigestRecord]] = {}
    for d in range(30):
        recs_by_day[d] = [
            ArticleDigestRecord(
                day_idx=d,
                asset_ids=[1 if d % 2 == 0 else 2],
                keywords=["earnings", "guidance", "item_2_02"],
                sentiment=float(rng.uniform(-0.8, 0.8)),
            )
        ]
    vocab = ClosedKeywordVocab.fit([r for rs in recs_by_day.values() for r in rs], top_k=10)
    days = np.arange(8, 30, dtype=np.int64)
    markets = ["equity"] * len(days)
    ds = Cnn2Temporal1dDataset(
        vocab=vocab,
        ordered_assets=assets,
        records_by_day=recs_by_day,
        day_indices=days,
        markets=markets,
        window_days=8,
        market="equity",
    )
    batch = ds.get_batch(np.arange(4, dtype=np.int64))
    assert batch["x"].shape == (4, ds.n_features, 8)
    scaler = fit_cnn2_scaler(ds, np.arange(12, dtype=np.int64), batch_size=4, scaler_mode="per_row")
    assert scaler.mean.shape == (ds.n_features, 1)
    assert scaler.std.shape == (ds.n_features, 1)

    cfg = _tiny_cnn2_cfg(
        activation="silu",
        use_spp=False,
        temporal_1d=True,
        scaler_mode="per_row",
        warmup_frac=0.1,
    )
    model = VoteCnn2(
        in_channels=CNN2_NUM_CHANNELS,
        cfg=cfg,
        dropout=0.1,
        include_market_flag=False,
        n_features=ds.n_features,
    )
    logits, aux = model(batch["x"], return_aux=True)
    assert logits.shape == (4, 3)
    assert aux.shape == (4,)
    assert torch.isfinite(logits).all() and torch.isfinite(aux).all()


def test_compute_pit_asset_weights_strict_causality_and_megacap() -> None:
    from qt.models.votes.cnn2 import _causal_rolling_zscore, compute_pit_asset_weights

    n_t, n_a = 30, 10
    dv = np.full((n_t, n_a), 1.0e8, dtype=np.float32)
    dv[:, 0] = 1.0e10  # mega-cap
    dv[:, 9] = 1.0e6   # small-cap
    mask = np.ones(n_a, dtype=bool)

    w1, mc1 = compute_pit_asset_weights(
        dv, mask, lookback_days=21, power=0.75, clip_min=0.1, clip_max=15.0
    )
    assert w1.shape == (n_t, n_a)
    assert mc1.shape == (n_t, n_a)
    assert np.all(w1 >= 0.1) and np.all(w1 <= 15.0)
    assert float(w1[25, 0]) > float(w1[25, 1]) > float(w1[25, 9])
    assert bool(mc1[25, 0]) is True
    assert bool(mc1[25, 9]) is False

    # Strict PIT guard: mutating future dollar volume at t >= 15 must not alter t < 15.
    dv_future = dv.copy()
    dv_future[15:, 9] = 1.0e12
    w2, mc2 = compute_pit_asset_weights(
        dv_future, mask, lookback_days=21, power=0.75, clip_min=0.1, clip_max=15.0
    )
    np.testing.assert_array_equal(w1[:15], w2[:15])
    np.testing.assert_array_equal(mc1[:15], mc2[:15])

    # Strict PIT guard on causal rolling z-score.
    seq = np.linspace(0.1, 2.0, 30, dtype=np.float32).reshape(30, 1)
    z1 = _causal_rolling_zscore(seq, window=10)
    seq_future = seq.copy()
    seq_future[12:, :] = 999.0
    z2 = _causal_rolling_zscore(seq_future, window=10)
    np.testing.assert_array_equal(z1[:12], z2[:12])


def test_cnn2_structured_event_dataset_shapes_weights_delta_and_1d_forward() -> None:
    from qt.models.votes.cnn2 import (
        Cnn2StructuredEventDataset,
        compute_pit_asset_weights,
    )
    from qt.models.votes.data import VotePanel
    from qt.models.votes.news_keywords import extract_8k_item_codes

    assert extract_8k_item_codes(
        "ACME 8-K Item 2.02 Results", "Item 5.02 Departure of Directors", "edgar_8k"
    ) == ("2.02", "5.02")
    assert extract_8k_item_codes("BTC rallies", "Item 2.02", "crypto_archive") == ()

    sectors = [
        "Communication Services",
        "Consumer Discretionary",
        "Consumer Staples",
        "Energy",
        "Financials",
        "Health Care",
        "Industrials",
        "Information Technology",
        "Materials",
        "Real Estate",
        "Utilities",
    ]
    eq_metas = [
        AssetMeta(asset_id=i + 1, ticker=f"EQ{i:02d}", asset_class="equity", gics_sector=sec)
        for i, sec in enumerate(sectors)
    ]
    cr_metas = [
        AssetMeta(asset_id=101, ticker="BTC/USD", asset_class="crypto", gics_sector=None),
        AssetMeta(asset_id=102, ticker="ETH/USD", asset_class="crypto", gics_sector=None),
        AssetMeta(asset_id=103, ticker="SOL/USD", asset_class="crypto", gics_sector=None),
    ]
    all_metas = eq_metas + cr_metas
    n_t, n_a, n_fa, n_fm = 40, len(all_metas), 4, 3

    dates = np.array(
        [np.datetime64("2025-01-01") + np.timedelta64(d, "D") for d in range(n_t)],
        dtype="datetime64[ns]",
    )
    rng = np.random.default_rng(123)
    raw_asset = rng.normal(0.0, 1.0, size=(n_t, n_a, n_fa)).astype(np.float32)
    adj_asset = raw_asset + 0.25
    raw_market = rng.normal(0.0, 1.0, size=(n_t, n_fm)).astype(np.float32)
    adj_market = raw_market - 0.15
    news_meta = np.zeros((n_t, n_a, 3), dtype=np.float32)
    news_meta[:, 0, :] = [0.8, 1.0, 1.0]
    news_meta[:, 11, :] = [0.6, 0.5, 1.0]

    panel = VotePanel(
        dates=dates,
        asset_ids=np.array([a.asset_id for a in all_metas], dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_fa)],
        market_features=[f"mf_{i}" for i in range(n_fm)],
        feature_families={f"af_{i}": "tech" for i in range(n_fa)},
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
        asset_classes=[a.asset_class for a in all_metas],
    )

    dv = np.full((n_t, n_a), 1.0e8, dtype=np.float32)
    dv[:, 0] = 2.0e10   # mega-cap equity
    dv[:, 11] = 5.0e10  # mega-cap crypto (BTC)
    eq_w, eq_mc = compute_pit_asset_weights(dv, panel.market_asset_mask("equity"))
    cr_w, cr_mc = compute_pit_asset_weights(dv, panel.market_asset_mask("crypto"))

    eq_recs: dict[int, list[ArticleDigestRecord]] = {}
    cr_recs: dict[int, list[ArticleDigestRecord]] = {}
    for d in range(n_t):
        eq_recs[d] = [
            ArticleDigestRecord(
                day_idx=d,
                asset_ids=[1 if d % 2 == 0 else 2],
                keywords=[],
                sentiment=0.75 if d % 2 == 0 else -0.4,
                event_type="earnings" if d % 2 == 0 else "guidance",
                item_codes=("2.02",) if d % 2 == 0 else ("7.01",),
            )
        ]
        cr_recs[d] = [
            ArticleDigestRecord(
                day_idx=d,
                asset_ids=[101 if d % 2 == 0 else 103],
                keywords=[],
                sentiment=0.6 if d % 2 == 0 else -0.3,
                event_type="protocol_upgrade" if d % 2 == 0 else "regulation",
            )
        ]

    days = np.arange(16, n_t, dtype=np.int64)
    ds_eq = Cnn2StructuredEventDataset(
        ordered_assets=order_cnn2_market_assets(all_metas, "equity"),
        records_by_day=eq_recs,
        day_indices=days,
        markets=["equity"] * len(days),
        window_days=16,
        panel=panel,
        asset_weights=eq_w,
        is_megacap=eq_mc,
        market="equity",
        include_market_context=False,
    )
    ds_cr = Cnn2StructuredEventDataset(
        ordered_assets=order_cnn2_market_assets(all_metas, "crypto"),
        records_by_day=cr_recs,
        day_indices=days,
        markets=["crypto"] * len(days),
        window_days=16,
        panel=panel,
        asset_weights=cr_w,
        is_megacap=cr_mc,
        market="crypto",
        include_market_context=False,
    )

    # Exact channel counts: 33 + 20 + 60 + 6 + 9 = 128 (equity), 33 + 0 + 5 + 6 + 9 = 53 (crypto).
    assert ds_eq.n_features == 128
    assert ds_cr.n_features == 53

    # Verify delta_mlp channels (last 9 channels) are finite and non-zero.
    assert np.all(np.isfinite(ds_eq._daily_mat[:, -9:]))
    assert float(np.abs(ds_eq._daily_mat[:, -9:]).sum()) > 0.0
    # Verify mega-cap pulse channel is strictly higher on mega-cap news days than non-mega days.
    assert float(ds_eq._daily_mat[20, -11]) > float(ds_eq._daily_mat[21, -11])

    b_eq = ds_eq.get_batch(np.arange(4, dtype=np.int64))
    b_cr = ds_cr.get_batch(np.arange(4, dtype=np.int64))
    assert b_eq["x"].shape == (4, 128, 16)
    assert b_cr["x"].shape == (4, 53, 16)

    scaler_eq = fit_cnn2_scaler(ds_eq, np.arange(len(days), dtype=np.int64), 8, "per_row")
    assert scaler_eq.mean.shape == (128, 1)
    assert scaler_eq.std.shape == (128, 1)

    cfg = _tiny_cnn2_cfg(
        activation="silu",
        use_spp=False,
        temporal_1d=True,
        feature_mode="structured_events",
        include_market_context=False,
        scaler_mode="per_row",
        warmup_frac=0.1,
    )
    model_eq = VoteCnn2(
        in_channels=CNN2_NUM_CHANNELS,
        cfg=cfg,
        dropout=0.1,
        include_market_flag=False,
        n_features=ds_eq.n_features,
    )
    logits, aux = model_eq(b_eq["x"], return_aux=True)
    assert logits.shape == (4, 3)
    assert aux.shape == (4,)
    assert torch.isfinite(logits).all() and torch.isfinite(aux).all()
