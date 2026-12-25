"""Wave 4 Meta Learner audit fix unit tests (CPU-safe, no DB required)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from qt.common.config import (
    CpcvCfg,
    HoldoutCfg,
    MetaModelCfg,
    ModelDefaults,
    ModelSettings,
    ValidationCfg,
    WalkForwardCfg,
)
from qt.models.meta.data import (
    N_ASSET_CLASSES,
    NEUTRAL_VOTE,
    VOTE_FEATURES_PER_MARKET,
    AssetInfo,
    AssetLabelRow,
    DigestEvent,
    MetaDayDataset,
    MetaScaler,
    RegimeRow,
    VoteRow,
    build_day_sample,
    build_meta_dataset,
    earliest_non_neutral_oof_date,
    meta_feature_dim,
    select_compact_asset_feature_indices,
)
from qt.models.meta.job import (
    DEFAULT_ISOTONIC_EPS,
    META_MODEL_NAME,
    FittedMetaSeed,
    IsotonicCalibrator,
    _build_warmup_cosine_scheduler,
    fit_meta,
    predict_ensemble_days,
    score_day,
)
from qt.models.meta.model import MetaLearner
from qt.models.slots import MARKETS, VOTE_SLOTS
from qt.models.train.device import DevicePlan
from qt.models.votes.data import VotePanel

CPU_PLAN = DevicePlan(device="cpu", autocast=None, compile=False, fused_adamw=False)


def _meta_cfg(
    *,
    layers: int = 3,
    heads: int = 4,
    d: int = 128,
    activation: str = "relu",
    include_regime: bool = True,
    include_portfolio_weight: bool = False,
) -> MetaModelCfg:
    return MetaModelCfg(
        layers=layers,
        heads=heads,
        d=d,
        activation=activation,  # type: ignore[arg-type]
        huber_delta=0.5,
        include_regime=include_regime,
        include_portfolio_weight=include_portfolio_weight,
        screened_only_equities=True,
        crypto_bypass_screen=True,
        micro_batch=8,
    )


def _make_realistic_panel(
    n_days: int = 80,
    n_assets: int = 6,
    start: datetime | None = None,
) -> tuple[VotePanel, dict[int, AssetInfo], list[datetime]]:
    rng = np.random.default_rng(42)
    t0 = start or datetime(2024, 1, 2, 23, 0, tzinfo=UTC)
    asofs = [t0 + timedelta(days=i) for i in range(n_days)]
    dates = (
        pd.DatetimeIndex(pd.to_datetime(asofs, utc=True))
        .as_unit("ns")
        .tz_localize(None)
        .to_numpy()
    )
    asset_features = [
        "ret_1d",
        "ret_5d",
        "ret_21d",
        "mom_12_1",
        "rvol_21d",
        "vol_z_21d",
        "amihud_21d",
        "rsi_14",
        "earn_surprise_last",
        # Derived / noisy features that compact mode should drop
        "ret_1d_tsz252",
        "ret_1d_xs",
        "ret_1d_xs_sec",
        "rvol_21d_tsz252",
        "hist_ok_252",
    ]
    feature_families = {
        "ret_1d": "price_returns",
        "ret_5d": "price_returns",
        "ret_21d": "price_returns",
        "mom_12_1": "price_returns",
        "rvol_21d": "price_vol",
        "vol_z_21d": "price_liquidity",
        "amihud_21d": "price_liquidity",
        "rsi_14": "price_trend",
        "earn_surprise_last": "earnings",
        "ret_1d_tsz252": "asset_ts_z",
        "ret_1d_xs": "xs_rank",
        "ret_1d_xs_sec": "xs_sector_rank",
        "rvol_21d_tsz252": "asset_ts_z",
        "hist_ok_252": "masks",
    }
    market_features = [f"mkt_{k}" for k in range(10)]
    fa = len(asset_features)
    fm = len(market_features)

    asset_ids = np.arange(1, n_assets + 1, dtype=np.int64)
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_assets, fa)).astype(np.float32)
    adj_asset = raw_asset + rng.normal(0.0, 0.05, size=(n_days, n_assets, fa)).astype(np.float32)
    raw_market = rng.normal(0.0, 1.0, size=(n_days, fm)).astype(np.float32)
    adj_market = raw_market.copy()
    news_meta = rng.uniform(0.0, 1.0, size=(n_days, n_assets, 3)).astype(np.float32)

    panel = VotePanel(
        dates=dates,
        asset_ids=asset_ids,
        asset_features=asset_features,
        market_features=market_features,
        feature_families=feature_families,
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
    )
    classes = ["equity", "equity", "equity", "etf", "crypto", "crypto"]
    tickers = ["AAPL", "MSFT", "NVDA", "SPY", "BTC/USD", "ETH/USD"]
    assets = {
        int(aid): AssetInfo(
            asset_id=int(aid),
            ticker=tickers[i % len(tickers)],
            asset_class=classes[i % len(classes)],
        )
        for i, aid in enumerate(asset_ids)
    }
    return panel, assets, asofs


def _make_labels(asofs: list[datetime], asset_ids: np.ndarray) -> list[AssetLabelRow]:
    rng = np.random.default_rng(123)
    labels: list[AssetLabelRow] = []
    for ts in asofs:
        for aid in asset_ids:
            mt = float(rng.normal(0.0, 1.0))
            lbl = 1 if mt > 0.2 else (-1 if mt < -0.2 else 0)
            labels.append(
                AssetLabelRow(
                    decision_at=ts,
                    known_at=ts + timedelta(days=2),
                    asset_id=int(aid),
                    label=lbl,
                    meta_target=mt,
                )
            )
    return labels


def _make_ms() -> ModelSettings:
    return ModelSettings(
        **{
            **ModelDefaults(
                lr=3.0e-4,
                weight_decay=5.0e-2,
                grad_clip=1.0,
                dropout=0.25,
                max_epochs=2,
                patience=2,
                min_delta=1e-6,
                val_frac=0.15,
                cal_frac=0.15,
                batch_size=16,
                accum_steps=1,
                seeds=1,
                calibration="isotonic",
                augmentation={
                    "bootstrap": False,
                    "mixup": False,
                    "mean_block": 5,
                    "mixup_alpha": 0.2,
                },
                gpu=None,
                split="none",
                split_ratio=[1, 1],
                compile="off",
                checkpointing=False,
                fused_ce=False,
            ).model_dump(),
            "kind": "meta",
        }
    )


def _make_val_cfg(first_train_end: date, holdout_start: date) -> ValidationCfg:
    return ValidationCfg(
        walk_forward=WalkForwardCfg(first_train_end=first_train_end, test_block_months=1),
        embargo_rows=2,
        cpcv=CpcvCfg(n_blocks=6, k_test=2),
        holdout=HoldoutCfg(start=holdout_start, unlock=False),
        nw_lag={"equity": 4, "etf": 4, "crypto": 6},
        keep_bar={"min_mean_ic": 0.03, "min_nw_t": 2.0},
        costs_bps_per_side={"equity": 10, "etf": 10, "crypto": 40},
        cost_stress=[1, 2, 3],
        calibration_bins=10,
        backtest={
            "top_fraction": 0.10,
            "periods_per_year": {"equity": 252, "etf": 252, "crypto": 365},
        },
        leak_ic_ceiling=0.30,
    )


# -------------------------------------------------------- 1. --compact retains per-asset features
def test_compact_mode_retains_curated_per_asset_features_and_enables_ranking():
    panel, assets, asofs = _make_realistic_panel(n_days=10, n_assets=6)
    cfg = _meta_cfg(include_regime=True, include_portfolio_weight=False)
    events = ["earnings", "macro_fed", "other"]

    compact_idx = select_compact_asset_feature_indices(panel)
    selected_names = [panel.asset_features[i] for i in compact_idx]
    assert selected_names == [
        "ret_1d",
        "ret_5d",
        "ret_21d",
        "mom_12_1",
        "rvol_21d",
        "vol_z_21d",
        "amihud_21d",
        "rsi_14",
        "earn_surprise_last",
    ]
    assert "ret_1d_tsz252" not in selected_names
    assert "ret_1d_xs" not in selected_names
    assert "hist_ok_252" not in selected_names

    votes = {("mlp", "equity"): VoteRow("oof", asofs[5], "mlp", "equity", 0.65, 0.15, 0.20, 0.76)}
    regime = RegimeRow(asofs[5], 0.7, 0.2, 0.1, "goldilocks")
    digests = [DigestEvent(asofs[5] - timedelta(days=1), (1,), 0.9, "earnings")]

    s_full = build_day_sample(
        panel,
        5,
        asofs[5],
        assets,
        cfg,
        votes_for_day=votes,
        regime_row=regime,
        digests=digests,
        events=events,
        compact_inputs=False,
    )
    s_compact = build_day_sample(
        panel,
        5,
        asofs[5],
        assets,
        cfg,
        votes_for_day=votes,
        regime_row=regime,
        digests=digests,
        events=events,
        compact_inputs=True,
    )

    vote_dim = len(VOTE_SLOTS) * len(MARKETS) * VOTE_FEATURES_PER_MARKET
    expected_compact_dim = len(compact_idx) + 3 + (1 + len(events)) + vote_dim + 7
    assert meta_feature_dim(panel, cfg, len(events), compact_inputs=True) == expected_compact_dim
    assert s_compact.features.shape == (6, expected_compact_dim)
    assert s_compact.features.shape[1] < s_full.features.shape[1]

    # Assets on the same day must have distinct feature vectors (not identical broadcasts!)
    assert not np.allclose(s_compact.features[0], s_compact.features[1])
    assert not np.allclose(s_compact.features[0], s_compact.features[2])

    # Cross-sectional ranking is possible: MetaLearner produces distinct scores per asset.
    torch.manual_seed(0)
    model = MetaLearner(
        in_dim=expected_compact_dim, cfg=cfg, n_asset_classes=N_ASSET_CLASSES, dropout=0.0
    )
    model.eval()
    x = torch.from_numpy(s_compact.features[None, :, :])
    cls = torch.from_numpy(s_compact.asset_class[None, :])
    mask = torch.ones((1, 6), dtype=torch.bool)
    with torch.no_grad():
        scores = model(x, cls, mask)[0].numpy()
    assert np.std(scores) > 1e-4


# ---------------------------------------------------------------- 2. OOF vote alignment
def test_oof_vote_alignment_drops_pre_oof_days_and_falls_back_gracefully():
    panel, assets, asofs = _make_realistic_panel(n_days=30, n_assets=4)
    labels = _make_labels(asofs, panel.asset_ids)
    cfg = _meta_cfg()
    holdout = HoldoutCfg(start=date(2025, 12, 1), unlock=False)

    # First 10 days have no votes, days 10..14 have neutral placeholder votes,
    # real non-neutral OOF votes start at day 15.
    oof_votes: list[VoteRow] = []
    for ts in asofs[10:15]:
        oof_votes.append(
            VoteRow(
                "oof",
                ts,
                "mlp",
                "equity",
                NEUTRAL_VOTE[0],
                NEUTRAL_VOTE[1],
                NEUTRAL_VOTE[2],
                NEUTRAL_VOTE[3],
            )
        )
    for ts in asofs[15:]:
        oof_votes.append(VoteRow("oof", ts, "mlp", "equity", 0.6, 0.2, 0.2, 0.75))

    earliest = earliest_non_neutral_oof_date(oof_votes)
    assert earliest == asofs[15].date()
    # Dropping the only slot with real votes yields None
    assert earliest_non_neutral_oof_date(oof_votes, drop_vote_slots={"mlp"}) is None

    # Aligned dataset drops days 0..14 (keeps 15 days)
    ds_aligned = build_meta_dataset(
        panel, assets, labels, oof_votes, cfg, holdout, align_to_oof_votes=True
    )
    assert len(ds_aligned) == 15
    assert ds_aligned.samples[0].decision_date == np.datetime64(asofs[15].date(), "D")

    # Unaligned dataset retains all 30 days
    ds_unaligned = build_meta_dataset(
        panel, assets, labels, oof_votes, cfg, holdout, align_to_oof_votes=False
    )
    assert len(ds_unaligned) == 30

    # Graceful fallback when no non-neutral OOF votes exist (e.g. empty or all neutral)
    ds_empty_votes = build_meta_dataset(
        panel, assets, labels, [], cfg, holdout, align_to_oof_votes=True
    )
    assert len(ds_empty_votes) == 30


def test_fit_meta_skips_empty_initial_fold_after_oof_alignment(tmp_path: Path):
    # Dataset starts 2024-03-01, while first_train_end is 2024-02-29 (so Fold 1 has 0 train rows).
    start = datetime(2024, 3, 1, 23, 0, tzinfo=UTC)
    panel, assets, asofs = _make_realistic_panel(n_days=95, n_assets=4, start=start)
    labels = _make_labels(asofs, panel.asset_ids)
    oof_votes = [VoteRow("oof", ts, "mlp", "equity", 0.55, 0.25, 0.20, 0.73) for ts in asofs]
    cfg = _meta_cfg(layers=3, heads=4, d=32, include_portfolio_weight=False)
    val_cfg = _make_val_cfg(first_train_end=date(2024, 2, 29), holdout_start=date(2025, 12, 1))

    ds = build_meta_dataset(panel, assets, labels, oof_votes, cfg, val_cfg.holdout)
    mock_settings = MagicMock()
    mock_settings.config.models.meta = cfg
    mock_settings.config.models.for_slot.return_value = _make_ms()
    mock_settings.config.models.llm.events = ["earnings", "other"]
    mock_settings.config.validation = val_cfg

    summary = fit_meta(
        conn=None,
        settings=mock_settings,
        dataset=ds,
        root=tmp_path,
        model_name=META_MODEL_NAME,
        skip_resource_check=True,
        device_plan=CPU_PLAN,
    )
    assert summary["n_folds"] >= 1


# ------------------------------------------------ 3. Model architecture & residual init scaling
def test_wave4_architecture_3l_4h_128d_and_residual_scaling():
    cfg_3 = _meta_cfg(layers=3, heads=4, d=128)
    cfg_1 = _meta_cfg(layers=1, heads=4, d=128)

    torch.manual_seed(7)
    m1 = MetaLearner(in_dim=32, cfg=cfg_1, n_asset_classes=N_ASSET_CLASSES, dropout=0.25)
    torch.manual_seed(7)
    m3 = MetaLearner(in_dim=32, cfg=cfg_3, n_asset_classes=N_ASSET_CLASSES, dropout=0.25)

    assert len(m3.blocks) == 3
    for blk in m3.blocks:
        assert blk.d == 128
        assert blk.heads == 4
        assert blk.d_head == 32
        assert blk.n_layers == 3

    # Residual projection stds scale by 1 / sqrt(2 * n_layers).
    # Ratio between 3-layer and 1-layer should be sqrt(1 / 3) ~= 0.577.
    expected_ratio = math.sqrt(1.0 / 3.0)
    fc2_ratio = float(
        (m3.blocks[0].fc2.weight.detach().std() / m1.blocks[0].fc2.weight.detach().std()).item()
    )
    out_ratio = float(
        (
            m3.blocks[0].out_proj.weight.detach().std()
            / m1.blocks[0].out_proj.weight.detach().std()
        ).item()
    )
    assert fc2_ratio == pytest.approx(expected_ratio, rel=0.05)
    assert out_ratio == pytest.approx(expected_ratio, rel=0.05)

    # Exact Kaiming std for fc2 at 3 layers: sqrt(2 / (4*128)) / sqrt(2 * 3)
    expected_fc2_std = math.sqrt(2.0 / 512.0) / math.sqrt(6.0)
    actual_fc2_std = float(m3.blocks[0].fc2.weight.detach().std().item())
    assert abs(actual_fc2_std - expected_fc2_std) / expected_fc2_std < 0.15


# ---------------------------------------------------------------- 4. Warmup + cosine LR schedule
def test_warmup_cosine_scheduler_curve():
    param = torch.nn.Parameter(torch.zeros(4))
    base_lr = 3.0e-4
    opt = torch.optim.AdamW([param], lr=base_lr)
    total_steps = 100
    sched = _build_warmup_cosine_scheduler(opt, total_steps=total_steps, warmup_frac=0.1)

    lrs: list[float] = []
    for _ in range(total_steps):
        lrs.append(float(opt.param_groups[0]["lr"]))
        opt.step()
        sched.step()

    # Step 0 starts at base_lr / warmup_steps (10% of peak)
    assert lrs[0] == pytest.approx(base_lr * 0.1, rel=1e-6)
    # Strictly increasing during warmup (steps 0..9)
    assert all(lrs[i] < lrs[i + 1] for i in range(9))
    # Hits peak base_lr at end of warmup (step 9)
    assert lrs[9] == pytest.approx(base_lr, rel=1e-6)
    # Monotonically decreasing during cosine decay (steps 10..99)
    assert all(lrs[i] >= lrs[i + 1] for i in range(10, total_steps - 1))
    # Decays smoothly near min_lr_ratio * base_lr without hitting 0
    assert 0.0 < lrs[-1] < base_lr * 0.05


# -------------------------------------------------------- 5. IsotonicCalibrator epsilon smoothing
def test_isotonic_calibrator_clips_with_eps_and_roundtrips(tmp_path: Path):
    # Perfectly separable scores would collapse to exact 0.0 and 1.0 without eps clipping
    s = np.linspace(-5.0, 5.0, 100)
    y = np.where(s > 0.0, 1, -1)

    cal = IsotonicCalibrator.fit(s, y)  # default eps=0.02
    assert cal.eps == pytest.approx(DEFAULT_ISOTONIC_EPS)
    preds = cal.predict(np.array([-100.0, -2.0, 0.0, 2.0, 100.0]))
    assert np.all(preds >= DEFAULT_ISOTONIC_EPS)
    assert np.all(preds <= 1.0 - DEFAULT_ISOTONIC_EPS)
    assert preds[0] == pytest.approx(0.02)
    assert preds[-1] == pytest.approx(0.98)
    assert np.all(np.diff(preds) >= -1e-12)

    # Custom eps roundtrip through save/load
    cal_custom = IsotonicCalibrator.fit(s, y, eps=0.05)
    p = tmp_path / "iso_custom.npz"
    cal_custom.save(p)
    loaded = IsotonicCalibrator.load(p)
    assert loaded.eps == pytest.approx(0.05)
    assert loaded.predict(np.array([-100.0, 100.0])).tolist() == pytest.approx([0.05, 0.95])

    # Single-sample edge case respects eps
    cal_one = IsotonicCalibrator.fit(np.array([1.0]), np.array([1]), eps=0.03)
    assert float(cal_one.predict(np.array([1.0]))[0]) == pytest.approx(0.97)

    # Invalid eps raises
    with pytest.raises(ValueError, match="isotonic_eps"):
        IsotonicCalibrator.fit(s, y, eps=0.5)


# ---------------------------------------------------------------- 6. GPU bf16 OOF inference path
def test_predict_ensemble_days_uses_cuda_bf16_when_available():
    panel, assets, asofs = _make_realistic_panel(n_days=6, n_assets=4)
    cfg = _meta_cfg(layers=2, heads=2, d=16)
    samples = [build_day_sample(panel, i, asofs[i], assets, cfg) for i in range(6)]
    ds = MetaDayDataset(samples)
    scaler = MetaScaler.fit_days(ds, np.array([0, 1, 2], dtype=np.int64))
    model = MetaLearner(in_dim=ds.in_dim, cfg=cfg, n_asset_classes=N_ASSET_CLASSES, dropout=0.0)
    seed = FittedMetaSeed(model=model, scaler=scaler, best_epoch=1, best_val_loss=0.1)

    # Always test CPU path
    cpu_preds = predict_ensemble_days([seed], ds, [3, 4, 5], batch_size=2, plan=CPU_PLAN)
    assert len(cpu_preds) == 3
    assert all(p.shape == (4,) and np.all(np.isfinite(p)) for p in cpu_preds)

    # Verify autocast("cuda", dtype=torch.bfloat16) is invoked on CUDA plan
    if torch.cuda.is_available():
        gpu_plan = DevicePlan(device="cuda:0", autocast="bfloat16", compile=False, fused_adamw=True)
        autocast_calls: list[tuple[str, torch.dtype]] = []
        orig_autocast = torch.amp.autocast

        def _spy_autocast(*args, **kwargs):
            dev_type = kwargs.get("device_type", args[0] if args else "")
            dt = kwargs.get("dtype", args[1] if len(args) > 1 else None)
            autocast_calls.append((str(dev_type), dt))
            return orig_autocast(*args, **kwargs)

        with patch("torch.amp.autocast", side_effect=_spy_autocast):
            gpu_preds = predict_ensemble_days([seed], ds, [3, 4, 5], batch_size=2, plan=gpu_plan)
        assert len(autocast_calls) >= 1
        assert all(dt == torch.bfloat16 and dev == "cuda" for dev, dt in autocast_calls)
        # Model is restored back to CPU after inference
        assert next(seed.model.parameters()).device.type == "cpu"
        for gp, cp in zip(gpu_preds, cpu_preds, strict=True):
            np.testing.assert_allclose(gp, cp, atol=5e-2, rtol=5e-2)


# ------------------------------------------------------------ 7. include_portfolio_weight: false
def test_include_portfolio_weight_false_in_data_and_inference(tmp_path: Path):
    panel, assets, asofs = _make_realistic_panel(n_days=6, n_assets=4)
    cfg_no_w = _meta_cfg(include_portfolio_weight=False)
    cfg_with_w = _meta_cfg(include_portfolio_weight=True)

    dim_no_w = meta_feature_dim(panel, cfg_no_w, n_events=2)
    dim_with_w = meta_feature_dim(panel, cfg_with_w, n_events=2)
    assert dim_with_w == dim_no_w + 1

    # Passing portfolio_weights dict when include_portfolio_weight=False must not alter features
    s1 = build_day_sample(
        panel, 2, asofs[2], assets, cfg_no_w, events=["earnings", "other"], portfolio_weights=None
    )
    s2 = build_day_sample(
        panel,
        2,
        asofs[2],
        assets,
        cfg_no_w,
        events=["earnings", "other"],
        portfolio_weights={1: 0.25, 2: -0.10},
    )
    assert s1.features.shape == (4, dim_no_w)
    np.testing.assert_array_equal(s1.features, s2.features)

    # In score_day, load_reconciled_portfolio_weights must NOT be called when disabled
    scaler = MetaScaler.fit_days(MetaDayDataset([s1]), np.array([0], dtype=np.int64))
    net = MetaLearner(in_dim=dim_no_w, cfg=cfg_no_w, n_asset_classes=N_ASSET_CLASSES, dropout=0.0)
    seed = FittedMetaSeed(model=net, scaler=scaler, best_epoch=1, best_val_loss=0.1)
    cal = IsotonicCalibrator.fit(np.array([-1.0, 1.0]), np.array([-1, 1]))
    artifact_meta = {
        "cfg": cfg_no_w.model_dump(mode="json"),
        "drop_vote_slots": [],
        "compact_inputs": False,
        "events": ["earnings", "other"],
    }

    fake_conn = MagicMock()
    fake_settings = MagicMock()
    fake_settings.config.models.llm.events = ["earnings", "other"]
    expected_df = pd.DataFrame(
        {"s": [0.1, 0.2, 0.3, 0.4], "c": [0.5, 0.5, 0.5, 0.5]},
        index=pd.Index([1, 2, 3, 4], name="asset_id", dtype="int64"),
    )

    with (
        patch("qt.models.meta.job.load_meta_artifacts", return_value=([seed], cal, artifact_meta)),
        patch("qt.models.meta.job.load_assets_info", return_value=assets),
        patch("qt.models.meta.job.load_live_votes", return_value=[]),
        patch("qt.models.meta.job.load_universe_weekly", return_value={}),
        patch("qt.models.meta.job.load_regime_rows", return_value=[]),
        patch("qt.models.meta.job.load_digest_events", return_value=[]),
        patch("qt.models.meta.job.load_reconciled_portfolio_weights") as mock_load_w,
        patch("qt.models.meta.job.write_meta_scores"),
        patch("qt.models.meta.job.load_meta_scores", return_value=expected_df),
    ):
        got = score_day(
            fake_conn,
            fake_settings,
            META_MODEL_NAME,
            1,
            "run_w0",
            asofs[2],
            portfolio_weights=None,
            root=tmp_path,
            panel=panel,
        )
        mock_load_w.assert_not_called()
        pd.testing.assert_frame_equal(got, expected_df)


# -------------------------------------------- 8. Pre-Wave-4 meta_learner@2 compact_inputs=true
def test_score_day_legacy_compact_artifact_and_fit_meta_persists_flag(tmp_path: Path):
    """Legacy compact meta_learner@2 (in_dim=57, no compact_asset_features key) scores cleanly."""
    import json

    panel, assets, asofs = _make_realistic_panel(n_days=10, n_assets=6)
    cfg = _meta_cfg(layers=2, heads=2, d=16, include_regime=True, include_portfolio_weight=False)
    events = ["earnings", "other"]

    # Legacy 57-dim sample: compact_inputs=True, compact_asset_features=False -> 50 vote + 7 regime.
    legacy_dim = meta_feature_dim(
        panel, cfg, len(events), compact_inputs=True, compact_asset_features=False
    )
    assert legacy_dim == 57
    s_legacy = build_day_sample(
        panel,
        4,
        asofs[4],
        assets,
        cfg,
        events=events,
        compact_inputs=True,
        compact_asset_features=False,
    )
    assert s_legacy.features.shape == (6, 57)

    scaler = MetaScaler.fit_days(MetaDayDataset([s_legacy]), np.array([0], dtype=np.int64))
    net = MetaLearner(in_dim=57, cfg=cfg, n_asset_classes=N_ASSET_CLASSES, dropout=0.0)
    seed = FittedMetaSeed(model=net, scaler=scaler, best_epoch=1, best_val_loss=0.1)
    cal = IsotonicCalibrator.fit(np.array([-1.0, 1.0]), np.array([-1, 1]))
    legacy_artifact_meta = {
        "in_dim": 57,
        "cfg": cfg.model_dump(mode="json"),
        "drop_vote_slots": [],
        "compact_inputs": True,
        "events": events,
    }

    fake_conn = MagicMock()
    fake_settings = MagicMock()
    fake_settings.config.models.llm.events = events
    expected_df = pd.DataFrame(
        {"s": [0.1] * 6, "c": [0.5] * 6},
        index=pd.Index([1, 2, 3, 4, 5, 6], name="asset_id", dtype="int64"),
    )

    with (
        patch(
            "qt.models.meta.job.load_meta_artifacts",
            return_value=([seed], cal, legacy_artifact_meta),
        ),
        patch("qt.models.meta.job.load_assets_info", return_value=assets),
        patch("qt.models.meta.job.load_live_votes", return_value=[]),
        patch("qt.models.meta.job.load_universe_weekly", return_value={}),
        patch("qt.models.meta.job.load_regime_rows", return_value=[]),
        patch("qt.models.meta.job.load_digest_events") as mock_digests,
        patch("qt.models.meta.job.write_meta_scores"),
        patch("qt.models.meta.job.load_meta_scores", return_value=expected_df),
    ):
        got = score_day(
            fake_conn,
            fake_settings,
            META_MODEL_NAME,
            2,
            "run_legacy",
            asofs[4],
            root=tmp_path,
            panel=panel,
        )
        mock_digests.assert_not_called()
        pd.testing.assert_frame_equal(got, expected_df)

    # Wave 4 fit_meta with compact_inputs=True persists compact_asset_features=True.
    panel_fit, assets_fit, asofs_fit = _make_realistic_panel(n_days=90, n_assets=4)
    labels_fit = _make_labels(asofs_fit, panel_fit.asset_ids)
    val_cfg_fit = _make_val_cfg(date(2024, 2, 15), date(2024, 6, 1))
    ds_compact = build_meta_dataset(
        panel_fit,
        assets_fit,
        labels_fit,
        [],
        cfg,
        val_cfg_fit.holdout,
        events=events,
        compact_inputs=True,
    )
    fit_settings = MagicMock()
    fit_settings.config.models.meta = cfg
    fit_settings.config.models.for_slot.return_value = _make_ms()
    fit_settings.config.validation = _make_val_cfg(date(2024, 2, 15), date(2024, 6, 1))
    fit_settings.config.models.llm.events = events

    res = fit_meta(
        None,
        fit_settings,
        dataset=ds_compact,
        root=tmp_path,
        compact_inputs=True,
        skip_resource_check=True,
        device_plan=CPU_PLAN,
    )
    saved_meta = json.loads((Path(res["model_dir"]) / "artifact_meta.json").read_text("utf-8"))
    assert saved_meta["compact_inputs"] is True
    assert saved_meta["compact_asset_features"] is True
    assert saved_meta["in_dim"] > 57
