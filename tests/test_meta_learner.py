"""Phase 10a Meta Learner unit & integration tests (CPU-only)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from qt.common.config import (
    HoldoutCfg,
    MetaModelCfg,
    ModelDefaults,
    ModelSettings,
    WalkForwardCfg,
)
from qt.models import slots
from qt.models.meta.data import (
    ASSET_CLASS_TO_ID,
    N_ASSET_CLASSES,
    NEUTRAL_VOTE,
    VOTE_FEATURES_PER_MARKET,
    AssetInfo,
    AssetLabelRow,
    DigestEvent,
    MetaDayDataset,
    MetaScaler,
    OOFLeakError,
    RegimeRow,
    VoteRow,
    build_day_sample,
    build_meta_dataset,
    collate_meta_days,
    meta_feature_dim,
    validate_oof_vote_rows,
)
from qt.models.meta.job import (
    META_MODEL_NAME,
    IsotonicCalibrator,
    build_parser,
    fit_meta,
    load_meta_artifacts,
    predict_day_scores,
)
from qt.models.meta.model import MetaLearner, masked_huber_loss
from qt.models.slots import MARKETS, VOTE_SLOTS
from qt.models.train.device import DevicePlan
from qt.models.votes.data import VotePanel

CPU_PLAN = DevicePlan(device="cpu", autocast=None, compile=False, fused_adamw=False)


# ---------------------------------------------------------------- synthetic helpers
def _meta_cfg(
    *,
    layers: int = 2,
    heads: int = 2,
    d: int = 16,
    activation: str = "relu",
    include_regime: bool = True,
    include_portfolio_weight: bool = True,
    screened_only_equities: bool = True,
    crypto_bypass_screen: bool = True,
) -> MetaModelCfg:
    return MetaModelCfg(
        layers=layers,
        heads=heads,
        d=d,
        activation=activation,  # type: ignore[arg-type]
        huber_delta=0.5,
        include_regime=include_regime,
        include_portfolio_weight=include_portfolio_weight,
        screened_only_equities=screened_only_equities,
        crypto_bypass_screen=crypto_bypass_screen,
        micro_batch=8,
    )


def _make_panel(n_days: int = 40, n_assets: int = 6, fa: int = 4, fm: int = 3) -> tuple[
    VotePanel, dict[int, AssetInfo], list[datetime]
]:
    rng = np.random.default_rng(7)
    start = datetime(2025, 1, 2, 23, 0, tzinfo=UTC)  # 18:00 ET
    asofs = [start + timedelta(days=i) for i in range(n_days)]
    dates = (
        pd.DatetimeIndex(pd.to_datetime(asofs, utc=True))
        .as_unit("ns")
        .tz_localize(None)
        .to_numpy()
    )
    asset_ids = np.arange(1, n_assets + 1, dtype=np.int64)
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_assets, fa)).astype(np.float32)
    adj_asset = raw_asset + rng.normal(0.0, 0.05, size=(n_days, n_assets, fa)).astype(np.float32)
    raw_market = rng.normal(0.0, 1.0, size=(n_days, fm)).astype(np.float32)
    adj_market = raw_market.copy()
    news_meta = np.zeros((n_days, n_assets, 3), dtype=np.float32)
    news_meta[:, 0, 2] = 1.0  # news_available on asset 1

    panel = VotePanel(
        dates=dates,
        asset_ids=asset_ids,
        asset_features=[f"af_{k}" for k in range(fa)],
        market_features=[f"mf_{k}" for k in range(fm)],
        feature_families={},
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


def _make_oof_votes(
    asofs: list[datetime], slots_to_emit: tuple[str, ...] = ("mlp", "cnn1")
) -> list[VoteRow]:
    rows: list[VoteRow] = []
    for i, ts in enumerate(asofs):
        for slot in slots_to_emit:
            for mkt in MARKETS:
                p_up = 0.4 + 0.01 * (i % 5)
                p_down = 0.3
                p_flat = 1.0 - p_up - p_down
                rows.append(
                    VoteRow(
                        kind="oof",
                        asof=ts,
                        slot=slot,
                        market=mkt,
                        p_up=p_up,
                        p_flat=p_flat,
                        p_down=p_down,
                        vote=p_up / (p_up + p_down),
                    )
                )
    return rows


# ---------------------------------------------------------------- 1. architecture & init
def test_meta_architecture_spec_12l_8h_256d_relu_kaiming():
    cfg = _meta_cfg(layers=12, heads=8, d=256, activation="relu")
    torch.manual_seed(0)
    model = MetaLearner(in_dim=32, cfg=cfg, n_asset_classes=N_ASSET_CLASSES, dropout=0.1)
    assert len(model.blocks) == 12
    for blk in model.blocks:
        assert blk.heads == 8
        assert blk.d == 256
        assert blk.d_head == 32
        assert isinstance(blk.act, nn.ReLU)
        assert blk.fc1.out_features == 1024
        assert blk.fc2.in_features == 1024
        # Kaiming-normal (fan_in, relu): expected std = sqrt(2 / fan_in)
        assert torch.all(blk.fc1.bias == 0.0)
        assert torch.all(blk.fc2.bias == 0.0)
        std_fc1 = float(blk.fc1.weight.detach().std().item())
        expected_std = (2.0 / 256.0) ** 0.5
        assert abs(std_fc1 - expected_std) / expected_std < 0.15

    x = torch.randn(2, 10, 32)
    cls = torch.randint(0, N_ASSET_CLASSES, (2, 10))
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[1, 7:] = False
    model.eval()
    out = model(x, cls, mask)
    assert out.shape == (2, 10)
    assert torch.isfinite(out).all()
    assert torch.all(out[1, 7:] == 0.0)


# ---------------------------------------------------------------- 2. permutation invariance
def test_cross_asset_permutation_invariance():
    torch.manual_seed(42)
    cfg = _meta_cfg(layers=3, heads=4, d=32, activation="relu")
    model = MetaLearner(in_dim=12, cfg=cfg, n_asset_classes=N_ASSET_CLASSES, dropout=0.0)
    model.eval()

    bsz, n_max, f_dim = 2, 11, 12
    x = torch.randn(bsz, n_max, f_dim)
    cls = torch.randint(0, N_ASSET_CLASSES, (bsz, n_max))
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, True, True, False, False, False],
            [True, True, True, True, True, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    with torch.no_grad():
        s_orig = model(x, cls, mask)

    perm = torch.tensor([5, 0, 9, 2, 10, 1, 4, 8, 3, 7, 6], dtype=torch.long)
    with torch.no_grad():
        s_perm = model(x[:, perm, :], cls[:, perm], mask[:, perm])

    # Un-permute back and verify exact match on every token.
    inv_perm = torch.argsort(perm)
    s_unperm = s_perm[:, inv_perm]
    torch.testing.assert_close(s_unperm, s_orig, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- 3. padded-mask isolation
def test_padded_mask_isolation_forward_and_backward():
    torch.manual_seed(123)
    cfg = _meta_cfg(layers=3, heads=4, d=32, activation="relu")
    model = MetaLearner(in_dim=10, cfg=cfg, n_asset_classes=N_ASSET_CLASSES, dropout=0.0)
    model.eval()

    x_clean = torch.randn(2, 9, 10)
    cls_clean = torch.randint(0, N_ASSET_CLASSES, (2, 9))
    mask = torch.tensor(
        [
            [True, True, True, True, True, False, False, False, False],
            [True, True, True, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    x_dirty = x_clean.clone()
    cls_dirty = cls_clean.clone()
    # Corrupt padded rows with huge values and NaNs.
    x_dirty[0, 5:, :] = 1.0e30
    x_dirty[1, 3:6, :] = float("nan")
    x_dirty[1, 6:, :] = -1.0e30
    cls_dirty[~mask] = 999

    s_clean = model(x_clean, cls_clean, mask)
    s_dirty = model(x_dirty, cls_dirty, mask)

    assert torch.isfinite(s_dirty).all()
    torch.testing.assert_close(s_dirty[mask], s_clean[mask], atol=0.0, rtol=0.0)
    assert torch.all(s_dirty[~mask] == 0.0)

    # Backward pass must also have zero NaNs when padded rows hold NaNs.
    target = torch.randn(2, 9)
    target[~mask] = float("nan")
    loss = masked_huber_loss(s_dirty, target, mask, delta=0.5)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    # All-padded batch row must not produce NaN.
    all_pad = torch.zeros(1, 5, dtype=torch.bool)
    s_empty = model(torch.randn(1, 5, 10), torch.zeros(1, 5, dtype=torch.long), all_pad)
    assert torch.isfinite(s_empty).all()
    assert torch.all(s_empty == 0.0)


# ---------------------------------------------------------------- 4. masked Huber loss
def test_masked_huber_loss_handles_empty_and_nan():
    pred = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    target = torch.tensor([[1.0, float("nan"), 0.0]])
    mask = torch.tensor([[True, True, False]])
    loss = masked_huber_loss(pred, target, mask, delta=0.5)
    assert float(loss.item()) == pytest.approx(0.0)
    loss.backward()
    assert torch.isfinite(pred.grad).all()

    # Zero valid tokens -> zero loss with valid grad_fn.
    pred2 = torch.tensor([[1.0, 2.0]], requires_grad=True)
    loss2 = masked_huber_loss(pred2, torch.tensor([[0.0, 0.0]]), torch.tensor([[False, False]]))
    assert float(loss2.item()) == 0.0
    loss2.backward()
    assert torch.all(pred2.grad == 0.0)


# ---------------------------------------------------------------- 5. strict OOF stacking guard
def test_oof_stacking_rejects_live_and_holdout_votes():
    holdout = HoldoutCfg(start=date(2025, 12, 1), unlock=False)
    good_vote = VoteRow(
        kind="oof",
        asof=datetime(2025, 6, 10, 22, 0, tzinfo=UTC),
        slot="mlp",
        market="equity",
        p_up=0.5,
        p_flat=0.2,
        p_down=0.3,
        vote=0.625,
    )
    validate_oof_vote_rows([good_vote], holdout)

    # Rejects kind='live'
    live_vote = VoteRow(
        kind="live",
        asof=datetime(2025, 6, 10, 22, 0, tzinfo=UTC),
        slot="mlp",
        market="equity",
        p_up=0.5,
        p_flat=0.2,
        p_down=0.3,
        vote=0.625,
    )
    with pytest.raises(OOFLeakError, match="non-OOF"):
        validate_oof_vote_rows([good_vote, live_vote], holdout)
    with pytest.raises(ValueError):
        validate_oof_vote_rows([live_vote], holdout)

    # Rejects holdout-date vote (on or after 2025-12-01)
    holdout_vote = VoteRow(
        kind="oof",
        asof=datetime(2025, 12, 1, 23, 0, tzinfo=UTC),
        slot="cnn1",
        market="crypto",
        p_up=0.6,
        p_flat=0.2,
        p_down=0.2,
        vote=0.75,
    )
    with pytest.raises(OOFLeakError, match="holdout"):
        validate_oof_vote_rows([good_vote, holdout_vote], holdout)

    # build_meta_dataset also enforces the guard directly
    panel, assets, asofs = _make_panel(n_days=5)
    cfg = _meta_cfg()
    with pytest.raises(OOFLeakError):
        build_meta_dataset(panel, assets, [], [live_vote], cfg, holdout)


# ---------------------------------------------------------------- 6. screening & ablations
def test_universe_screening_crypto_bypass_ablations_and_digest():
    panel, assets, asofs = _make_panel(n_days=10)
    cfg = _meta_cfg(screened_only_equities=True, crypto_bypass_screen=True)
    events = ["earnings", "macro_fed", "other"]

    # Only asset 1 (equity) is in weekly screen; assets 2,3 (equity) should be filtered out,
    # asset 4 (etf) and assets 5,6 (crypto) must be retained!
    wk = date(2025, 1, 1)
    universe_weekly = {wk: {1}}
    votes = {
        ("mlp", "equity"): VoteRow("oof", asofs[5], "mlp", "equity", 0.7, 0.1, 0.2, 0.777),
        ("cnn1", "crypto"): VoteRow("oof", asofs[5], "cnn1", "crypto", 0.2, 0.3, 0.5, 0.285),
    }
    regime = RegimeRow(asofs[5], 0.7, 0.2, 0.1, "goldilocks")
    digests = [
        DigestEvent(asofs[5] - timedelta(days=2), (1, 5), 0.8, "earnings"),
        DigestEvent(asofs[5] + timedelta(hours=1), (1,), -1.0, "macro_fed"),  # future: excluded!
    ]
    weights = {1: 0.12, 5: 0.05}

    s_full = build_day_sample(
        panel,
        5,
        asofs[5],
        assets,
        cfg,
        universe_weekly=universe_weekly,
        votes_for_day=votes,
        regime_row=regime,
        digests=digests,
        events=events,
        portfolio_weights=weights,
    )
    assert list(s_full.asset_ids) == [1, 4, 5, 6]
    assert list(s_full.asset_class) == [
        ASSET_CLASS_TO_ID["equity"],
        ASSET_CLASS_TO_ID["etf"],
        ASSET_CLASS_TO_ID["crypto"],
        ASSET_CLASS_TO_ID["crypto"],
    ]
    assert s_full.features.shape == (4, meta_feature_dim(panel, cfg, len(events)))
    # Portfolio weight is the last column
    assert float(s_full.features[0, -1]) == pytest.approx(0.12)
    assert float(s_full.features[1, -1]) == pytest.approx(0.0)
    assert float(s_full.features[2, -1]) == pytest.approx(0.05)

    # Drop 'mlp' vote slot (EXP-002): mlp equity slice becomes neutral prior with available=0
    s_drop = build_day_sample(
        panel,
        5,
        asofs[5],
        assets,
        cfg,
        universe_weekly=universe_weekly,
        votes_for_day=votes,
        regime_row=regime,
        digests=digests,
        events=events,
        portfolio_weights=weights,
        drop_vote_slots={"mlp"},
    )
    assert s_drop.features.shape == s_full.features.shape
    # Vote block starts before regime (7) + weight (1)
    vote_dim = len(VOTE_SLOTS) * len(MARKETS) * VOTE_FEATURES_PER_MARKET
    vote_start = s_full.features.shape[1] - 1 - 7 - vote_dim
    mlp_eq_full = s_full.features[0, vote_start : vote_start + 5]
    mlp_eq_drop = s_drop.features[0, vote_start : vote_start + 5]
    assert float(mlp_eq_full[4]) == 1.0  # available=1
    assert np.allclose(mlp_eq_drop, NEUTRAL_VOTE)  # dropped -> neutral prior + available=0

    # Compact inputs (EXP-003): votes + regime only
    s_compact = build_day_sample(
        panel,
        5,
        asofs[5],
        assets,
        cfg,
        universe_weekly=universe_weekly,
        votes_for_day=votes,
        regime_row=regime,
        compact_inputs=True,
    )
    assert s_compact.features.shape == (4, vote_dim + 7)
    assert s_compact.features.shape[1] < s_full.features.shape[1]

    # Unknown drop slot raises ValueError
    with pytest.raises(ValueError, match="unknown vote slots"):
        build_day_sample(panel, 5, asofs[5], assets, cfg, drop_vote_slots={"not_a_slot"})


# ---------------------------------------------------------------- 7. isotonic monotonicity
def test_isotonic_calibrator_monotonicity_and_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(0)
    s = rng.normal(0.0, 1.0, size=200)
    probs = 1.0 / (1.0 + np.exp(-2.0 * s))
    y = np.where(rng.random(200) < probs, 1, -1)
    # Mix in some flat (0) labels which must be ignored by isotonic fit
    y[:20] = 0

    cal = IsotonicCalibrator.fit(s, y)
    grid = np.linspace(-5.0, 5.0, 101)
    c = cal.predict(grid)
    assert np.all(np.isfinite(c))
    assert np.all((c >= 0.0) & (c <= 1.0))
    assert np.all(np.diff(c) >= -1e-12)

    p = tmp_path / "isotonic.npz"
    cal.save(p)
    cal2 = IsotonicCalibrator.load(p)
    np.testing.assert_array_equal(cal2.predict(grid), c)

    # Empty non-zero labels fallback -> flat 0.5
    cal_empty = IsotonicCalibrator.fit(np.array([0.1, 0.2]), np.array([0, 0]))
    np.testing.assert_allclose(cal_empty.predict(np.array([-1.0, 1.0])), [0.5, 0.5])


# ---------------------------------------------------------------- 8. end-to-end walk-forward fit
def test_end_to_end_walk_forward_fit_and_artifact_roundtrip(settings, tmp_path: Path):
    # Build 65 daily samples spanning 2025-01-02 .. 2025-03-07 (< holdout 2025-12-01)
    panel, assets, asofs = _make_panel(n_days=65, n_assets=6, fa=4, fm=2)
    cfg = _meta_cfg(layers=2, heads=2, d=16, activation="relu")
    holdout = HoldoutCfg(start=date(2025, 12, 1), unlock=False)
    oof_votes = _make_oof_votes(asofs)
    regimes = [RegimeRow(ts, 0.6, 0.3, 0.1, "goldilocks") for ts in asofs]

    rng = np.random.default_rng(11)
    labels: list[AssetLabelRow] = []
    for ts in asofs:
        for aid in panel.asset_ids:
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

    dataset = build_meta_dataset(
        panel=panel,
        assets=assets,
        labels=labels,
        oof_votes=oof_votes,
        cfg=cfg,
        holdout=holdout,
        regime_rows=regimes,
        events=["earnings", "other"],
    )
    assert len(dataset) == 65

    # Clone repo ValidationCfg with tiny walk-forward horizon for fast CPU-only test.
    val_cfg = settings.config.validation.model_copy(
        update={
            "holdout": holdout,
            "walk_forward": WalkForwardCfg(
                first_train_end=date(2025, 2, 10), test_block_months=1
            ),
        }
    )
    ms = ModelSettings(
        **{
            **ModelDefaults(
                lr=1e-2,
                weight_decay=1e-2,
                grad_clip=1.0,
                dropout=0.0,
                max_epochs=2,
                patience=2,
                min_delta=1e-6,
                val_frac=0.15,
                cal_frac=0.15,
                batch_size=16,
                accum_steps=1,
                seeds=2,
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

    mock_settings = MagicMock()
    mock_settings.config.models.meta = cfg
    mock_settings.config.models.for_slot.return_value = ms
    mock_settings.config.models.llm.events = ["earnings", "other"]
    mock_settings.config.validation = val_cfg

    summary = fit_meta(
        conn=None,
        settings=mock_settings,
        dataset=dataset,
        root=tmp_path,
        model_name=META_MODEL_NAME,
        skip_resource_check=True,
        device_plan=CPU_PLAN,
    )
    assert summary["slot"] == "meta"
    assert summary["model"] == META_MODEL_NAME
    assert summary["n_folds"] >= 1
    out_dir = Path(summary["model_dir"])
    assert (out_dir / "artifact_meta.json").exists()
    assert (out_dir / "isotonic.npz").exists()
    assert (out_dir / "seed_0" / "weights.pt").exists()
    assert (out_dir / "seed_0" / "scaler.npz").exists()
    assert (out_dir / "seed_1" / "weights.pt").exists()

    # Load back onto CPU and score a day
    seeds, calibrator, meta = load_meta_artifacts(out_dir)
    assert len(seeds) == 2
    assert meta["in_dim"] == dataset.in_dim
    df = predict_day_scores(seeds, calibrator, dataset.samples[-1])
    assert list(df.columns) == ["s", "c"]
    assert df.index.name == "asset_id"
    assert len(df) == len(dataset.samples[-1].asset_ids)
    assert np.all(np.isfinite(df["s"].to_numpy()))
    assert np.all((df["c"].to_numpy() >= 0.0) & (df["c"].to_numpy() <= 1.0))


# ---------------------------------------------------------------- 9. slots.run_chain dispatch
def test_slots_run_chain_dispatches_active_meta_and_preserves_stub(monkeypatch):
    asof = datetime(2025, 11, 20, 23, 0, tzinfo=UTC)
    baseline_scores = pd.DataFrame(
        {"s": [0.5, -0.2], "c": [0.7, 0.3]},
        index=pd.Index([1, 2], name="asset_id", dtype="int64"),
    )
    expected_meta = pd.DataFrame(
        {"s": [0.9, 0.1], "c": [0.85, 0.55]},
        index=pd.Index([1, 2], name="asset_id", dtype="int64"),
    )

    active_map = {s: (slots.stub_name(s), slots.STUB_VERSION) for s in slots.SLOT_NAMES}
    active_map["meta"] = ("meta_learner", 1)

    monkeypatch.setattr(slots, "ensure_stubs", lambda conn: None)
    monkeypatch.setattr(slots.registry, "active", lambda conn, slot: active_map[slot])
    monkeypatch.setattr(
        slots,
        "active_versions",
        lambda conn: {k: f"{v[0]}@{v[1]}" for k, v in active_map.items()},
    )
    monkeypatch.setattr(slots, "svm_stub", lambda conn, ids: 0)
    monkeypatch.setattr(slots, "market_labels", lambda conn, settings, t, hs: {})
    monkeypatch.setattr(slots, "vote_stub_slot", lambda conn, slot, labs, rid, t: [])

    from qt.news import quota

    monkeypatch.setattr(quota, "candidates", lambda conn, t, wh: [])
    monkeypatch.setattr(quota, "select", lambda conn, t, wh, q, m, v: [])

    called: dict[str, object] = {}

    def _fake_score_day(conn, settings, model_name, version, run_id, t, portfolio_weights=None):
        called.update(model_name=model_name, version=version, run_id=run_id, asof=t)
        return expected_meta

    import qt.models.meta.job as meta_job

    monkeypatch.setattr(meta_job, "score_day", _fake_score_day)

    fake_conn = MagicMock()
    fake_settings = MagicMock()
    fake_settings.config.models.news.window_hours = 24
    fake_settings.config.models.news.quota_per_day = 150
    fake_settings.config.validation.holdout.start = date(2025, 12, 1)

    got = slots.run_chain(fake_conn, fake_settings, "run_meta_1", asof, baseline_scores)
    pd.testing.assert_frame_equal(got, expected_meta)
    assert called == {
        "model_name": "meta_learner",
        "version": 1,
        "run_id": "run_meta_1",
        "asof": asof,
    }

    # Stub meta still calls meta_stub unchanged
    active_map["meta"] = (slots.stub_name("meta"), slots.STUB_VERSION)
    stub_called = []
    monkeypatch.setattr(
        slots,
        "meta_stub",
        lambda conn, rid, t, sc: (stub_called.append(rid), sc)[1],
    )
    got_stub = slots.run_chain(fake_conn, fake_settings, "run_stub_1", asof, baseline_scores)
    pd.testing.assert_frame_equal(got_stub, baseline_scores)
    assert stub_called == ["run_stub_1"]

    # Non-stub market_transformer is now allowed in run_chain (executes during exec_place)
    active_map["market_transformer"] = ("mkt_tx", 1)
    got_mt = slots.run_chain(fake_conn, fake_settings, "run_mt_1", asof, baseline_scores)
    pd.testing.assert_frame_equal(got_mt, baseline_scores)


# ---------------------------------------------------------------- 10. scaler & CLI
def test_meta_scaler_ignores_padded_and_nan(tmp_path: Path):
    panel, assets, asofs = _make_panel(n_days=3, n_assets=4, fa=2, fm=1)
    panel.raw_asset[0, 0, 0] = np.nan
    cfg = _meta_cfg()
    samples = [build_day_sample(panel, i, asofs[i], assets, cfg) for i in range(3)]
    ds = MetaDayDataset(samples)
    scaler = MetaScaler.fit_days(ds, np.array([0, 1], dtype=np.int64))
    p = tmp_path / "scaler.npz"
    scaler.save(p)
    loaded = MetaScaler.load(p)
    np.testing.assert_array_equal(loaded.mean, scaler.mean)
    np.testing.assert_array_equal(loaded.std, scaler.std)

    batch = collate_meta_days(samples)
    z = loaded.transform_tensor(batch["x"], batch["mask"])
    assert torch.isfinite(z).all()


def test_meta_cli_parser_flags():
    ap = build_parser()
    args = ap.parse_args(["--fit", "--drop-slot", "mlp", "--drop-slot", "polymarket", "--compact"])
    assert args.fit is True
    assert args.score is False
    assert args.drop_slot == ["mlp", "polymarket"]
    assert args.compact is True

    args2 = ap.parse_args(["--score", "--version", "2", "--run-id", "r42"])
    assert args2.score is True
    assert args2.version == 2
    assert args2.run_id == "r42"
