"""Wave 4 unit tests for Phase 9 vote models covering all 5 audit fixes."""

from __future__ import annotations

import gc
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from qt.common.config import (
    AugmentCfg,
    ModelSettings,
    VoteCnn1Cfg,
    VoteMlpCfg,
    VotePolymarketCfg,
    load,
)
from qt.models.train.device import DevicePlan
from qt.models.train.split import Inner
from qt.models.train.streaming import train_streaming_one
from qt.models.votes.cnn1 import (
    Cnn1VoteDataset,
    VoteCnn1,
    build_market_cross_section_tables,
    cnn1_vote_loss,
    compute_balanced_class_weights,
    train_cnn1_seeds,
)
from qt.models.votes.data import (
    VotePanel,
    build_vote_panel_from_db,
    export_vote_panel,
    open_vote_panel,
)
from qt.models.votes.eval import evaluate_oof_votes
from qt.models.votes.mlp import MlpVoteDataset, VoteMlp
from qt.models.votes.polymarket import PolymarketVoteDataset, VotePolymarket
from qt.models.votes.transformer import (
    DigestWordTokens,
    TransformerVoteDataset,
    _nanmean_assets,
    precompute_daily_asset_means,
)


def _tiny_ms(**overrides: Any) -> ModelSettings:
    base: dict[str, Any] = {
        "kind": "vote",
        "lr": 5e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "dropout": 0.0,
        "max_epochs": 15,
        "patience": 10,
        "min_delta": 0.0,
        "val_frac": 0.15,
        "cal_frac": 0.10,
        "batch_size": 16,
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
    return ModelSettings(**base)


def _make_mixed_7day_panel(
    n_days: int = 35,
    n_eq: int = 4,
    n_cr: int = 2,
    n_af: int = 3,
    n_mf: int = 2,
    *,
    include_asset_classes: bool = True,
    holiday_day_idx: int | None = 10,
    seed: int = 42,
) -> VotePanel:
    """Create a 7-day calendar panel where equities are NaN on Sat/Sun/holiday & crypto is 24/7."""
    rng = np.random.default_rng(seed)
    # 2024-01-01 is a Monday.
    start = datetime(2024, 1, 1, 23, 0, tzinfo=UTC)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    np_dates = np.array(
        [np.datetime64(d.replace(tzinfo=None), "ns") for d in dates], dtype="datetime64[ns]"
    )

    n_a = n_eq + n_cr
    raw_asset = np.full((n_days, n_a, n_af), np.nan, dtype=np.float32)
    for t, dt in enumerate(dates):
        is_wknd = dt.weekday() >= 5
        is_hol = holiday_day_idx is not None and t == holiday_day_idx
        if not is_wknd and not is_hol:
            # Equities centered around +10.0
            raw_asset[t, :n_eq, :] = 10.0 + rng.normal(0.0, 0.2, size=(n_eq, n_af)).astype(
                np.float32
            )
        # Crypto trades 24/7, centered around -10.0
        raw_asset[t, n_eq:, :] = -10.0 + rng.normal(0.0, 0.2, size=(n_cr, n_af)).astype(np.float32)

    adj_asset = raw_asset.copy()
    raw_market = rng.normal(0.0, 1.0, size=(n_days, n_mf)).astype(np.float32)
    adj_market = raw_market.copy()
    news_meta = np.zeros((n_days, n_a, 3), dtype=np.float32)
    asset_classes = (["equity"] * n_eq + ["crypto"] * n_cr) if include_asset_classes else None

    return VotePanel(
        dates=np_dates,
        asset_ids=np.arange(1, n_a + 1, dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_af)],
        market_features=[f"mf_{i}" for i in range(n_mf)],
        feature_families={f"af_{i}": "returns" for i in range(n_af)},
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
        asset_classes=asset_classes,
    )


# ---------------------------------------------------------------- Fix 1: NULL asset_id market feats
def test_fix1_build_vote_panel_populates_null_asset_id_market_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Postgres stores market/macro/regime features with asset_id IS NULL (None)."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Spec:
        name: str
        kind: str
        group: str
        version: int = 1

    fake_specs = [
        _Spec("ret_1d", "asset", "returns", 1),
        _Spec("vix_level", "market", "volatility", 1),
        _Spec("hmm_stress", "market", "regime", 1),
    ]
    import qt.features.catalog as feat_cat
    import qt.features.registry as feat_reg

    monkeypatch.setattr(feat_cat, "register_all", lambda _cfg: None)
    monkeypatch.setattr(feat_reg, "current_specs", lambda: fake_specs)

    t0 = datetime(2025, 1, 2, 23, 0, tzinfo=UTC)
    t1 = datetime(2025, 1, 3, 23, 0, tzinfo=UTC)
    settings = load()
    offset = settings.config.models.llm.infer.news_feature_version_offset

    feature_rows = [
        # Asset rows
        (t0, 101, "ret_1d", 1, 0.02),
        (t1, 101, "ret_1d", 1, -0.01),
        # Market rows with asset_id=None (Postgres NULL)
        (t0, None, "vix_level", 1, 18.5),
        (t0, None, "vix_level", 1 + offset, 19.25),
        (t1, None, "vix_level", 1, 21.0),
        # Also verify legacy asset_id=0 still works
        (t0, 0, "hmm_stress", 1, 0.35),
        (t1, None, "hmm_stress", 1, 0.75),
    ]

    class _Cur:
        def __init__(self) -> None:
            self._done = False

        def __enter__(self) -> _Cur:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        def execute(self, _sql: str, _params: Any = None) -> None:
            self._done = False

        def fetchmany(self, _n: int) -> list[tuple[Any, ...]]:
            if self._done:
                return []
            self._done = True
            return feature_rows

    class _Conn:
        def execute(self, sql: str, _params: Any = None) -> Any:
            class _Res:
                def __init__(self, rows: list[tuple[Any, ...]]) -> None:
                    self._rows = rows

                def fetchall(self) -> list[tuple[Any, ...]]:
                    return self._rows

            low = sql.lower()
            if "select distinct asof" in low:
                return _Res([(t0,), (t1,)])
            if "from assets" in low:
                return _Res([(101, "equity"), (102, "crypto")])
            raise AssertionError(f"unexpected SQL: {sql}")

        def cursor(self) -> _Cur:
            return _Cur()

    panel = build_vote_panel_from_db(_Conn(), settings, tmp_path / "panel")  # type: ignore[arg-type]
    vix_k = panel.market_features.index("vix_level")
    hmm_k = panel.market_features.index("hmm_stress")

    assert np.isclose(panel.raw_market[0, vix_k], 18.5)
    assert np.isclose(panel.adj_market[0, vix_k], 19.25)
    assert np.isclose(panel.raw_market[1, vix_k], 21.0)
    assert np.isclose(panel.adj_market[1, vix_k], 21.0)  # fallback to raw
    assert np.isclose(panel.raw_market[0, hmm_k], 0.35)
    assert np.isclose(panel.raw_market[1, hmm_k], 0.75)
    assert panel.asset_classes == ["equity", "crypto"]


# ---------------------------------------------------------------- Fix 2: 7-day calendar separation
@pytest.mark.parametrize("include_asset_classes", [True, False])
def test_fix2_equity_crypto_separation_and_xnys_session_alignment(
    include_asset_classes: bool,
) -> None:
    """Equity cross-section excludes crypto and skips Sat/Sun/holidays; crypto stays 24/7."""
    panel = _make_mixed_7day_panel(
        n_days=35, n_eq=4, n_cr=2, n_af=3, n_mf=2, include_asset_classes=include_asset_classes
    )
    eq_mask = panel.market_asset_mask("equity")
    cr_mask = panel.market_asset_mask("crypto")
    assert eq_mask.tolist() == [True, True, True, True, False, False]
    assert cr_mask.tolist() == [False, False, False, False, True, True]

    sessions = panel.equity_session_indices()
    # Day 10 is our injected mid-week holiday; Sat/Sun are weekdays 5, 6.
    assert 10 not in sessions
    for s in sessions:
        assert pd.Timestamp(panel.dates[int(s)]).weekday() < 5

    # CNN1 cross_section mode: equity sample on Friday day 32 (window=10) has 0 NaN columns
    # and all asset mean rows near +10.0 (zero crypto -10.0 contamination).
    cs_tables = build_market_cross_section_tables(panel)
    ds_cnn = Cnn1VoteDataset(
        panel,
        day_indices=[32, 33],  # 32 = Fri, 33 = Sat
        markets=["equity", "crypto"],
        window_days=10,
        row_mode="cross_section",
        cs_tables=cs_tables,
    )
    batch = ds_cnn.get_batch(np.array([0, 1]))
    assert isinstance(batch, torch.Tensor)
    mean_rows = [i for i, (_, name, _) in enumerate(ds_cnn.row_specs) if name.endswith("__mean")]
    assert len(mean_rows) == 3

    # Equity sample: mask is all 1.0 (no weekend/holiday NaN columns), values near +10.0
    assert torch.all(batch[0, 1, mean_rows, :] == 1.0)
    assert float(batch[0, 0, mean_rows, :].mean()) > 8.0

    # Crypto sample on Saturday: mask is all 1.0 (24/7), values near -10.0
    assert torch.all(batch[1, 1, mean_rows, :] == 1.0)
    assert float(batch[1, 0, mean_rows, :].mean()) < -8.0

    # MLP cross_section mode also skips weekends/holiday for equity targets
    ds_mlp = MlpVoteDataset(
        panel,
        day_indices=[32, 33],
        markets=["equity", "crypto"],
        window_days=5,
        input_mode="cross_section",
        return_dict=True,
    )
    mlp_batch = ds_mlp.get_batch(np.array([0, 1]))
    assert isinstance(mlp_batch, dict)
    assert torch.isfinite(mlp_batch["x"]).all()


# ---------------------------------------------------------------- Fix 3: MLP & Polymarket
def test_fix3_mlp_cross_section_compact_dim_and_separate_market_heads() -> None:
    """cross_section mode stays compact regardless of asset count; separate heads fix inversion."""
    panel = _make_mixed_7day_panel(n_days=40, n_eq=40, n_cr=10, n_af=4, n_mf=3, seed=7)
    ds_full = MlpVoteDataset(
        panel, [20, 20], ["equity", "crypto"], window_days=5, input_mode="full"
    )
    ds_cs = MlpVoteDataset(
        panel,
        [20, 20],
        ["equity", "crypto"],
        window_days=5,
        input_mode="cross_section",
        return_dict=True,
    )
    # Full: 5 * (2*50*4 + 2*3 + 50*3) + 1 = 2781; cross_section: 5 * (10*4 + 2*3 + 3) = 245
    assert ds_cs.in_dim < ds_full.in_dim / 5

    # Separate market heads allow opposite equity vs crypto targets for identical inputs
    rng = np.random.default_rng(123)
    n_days = 40
    days = np.repeat(np.arange(10, n_days, dtype=np.int64), 2)
    mkts = ["equity", "crypto"] * (n_days - 10)
    # Equity = +1 when signal > 0; Crypto = -1 when signal > 0 (exact inversion!)
    sig = rng.normal(0.0, 1.0, size=n_days).astype(np.float32)
    panel.raw_market[:, 0] = sig
    panel.adj_market[:, 0] = sig
    y = np.array(
        [
            (1 if sig[d] > 0 else -1) if m == "equity" else (-1 if sig[d] > 0 else 1)
            for d, m in zip(days, mkts, strict=True)
        ],
        dtype=np.int64,
    )

    ds = MlpVoteDataset(
        panel, days, mkts, window_days=3, input_mode="cross_section", return_dict=True
    )
    cfg = VoteMlpCfg(
        window_days=3,
        hidden=32,
        layers=2,
        input_mode="cross_section",
        separate_market_heads=True,
        micro_batch=16,
    )
    model = VoteMlp(ds.in_dim, cfg, dropout=0.0)
    assert model.head_crypto_weight is not None
    # Identical x with different market_flag produces different logits
    x_same = torch.randn(2, ds.in_dim)
    logits = model(x_same, market_flag=torch.tensor([0.0, 1.0]))
    assert not torch.allclose(logits[0], logits[1])

    inner = Inner(fit=np.arange(0, 40), val=np.arange(40, 50), cal=np.arange(50, 60))
    ms = _tiny_ms(max_epochs=25, patience=15, lr=1e-2)
    plan = DevicePlan("cpu", None, False, False)
    fitted = train_streaming_one(
        lambda: VoteMlp(ds.in_dim, cfg, dropout=0.0), ds, y, inner, ms, plan, seed=0, batch_size=16
    )
    probs = fitted.predict_for(ds, inner.fit, batch_size=16)
    acc = float((np.argmax(probs, axis=1) == (y[inner.fit] + 1)).mean())
    assert acc > 0.80


def test_fix3_polymarket_dedicated_branch_and_cross_section_training() -> None:
    """VotePolymarket projects poly features via dedicated branch concatenated at penultimate."""
    panel = _make_mixed_7day_panel(n_days=30, n_eq=6, n_cr=2, n_af=3, n_mf=2, seed=9)
    rng = np.random.default_rng(9)
    poly = rng.normal(0.0, 1.0, size=(30, 12)).astype(np.float32)
    days = np.repeat(np.arange(8, 30, dtype=np.int64), 2)
    mkts = ["equity", "crypto"] * 22

    ds = PolymarketVoteDataset(
        panel,
        poly,
        days,
        mkts,
        window_days=5,
        input_mode="cross_section",
        return_dict=True,
    )
    assert ds.poly_dim == 5 * 12
    cfg = VotePolymarketCfg(
        window_days=5,
        hidden=32,
        layers=2,
        input_mode="cross_section",
        separate_market_heads=True,
        poly_branch_dim=16,
        min_months=0,
        micro_batch=8,
    )
    model = VotePolymarket(ds.in_dim, cfg, dropout=0.0, poly_dim=ds.poly_dim)
    assert model.poly_proj is not None
    assert model.head.in_features == 32 + 16
    assert model.head_crypto_weight is not None
    assert model.head_crypto_weight.shape == (3, 32 + 16)

    batch = ds.get_batch(np.arange(4))
    assert isinstance(batch, dict)
    logits = model(torch.nan_to_num(batch["x"]), market_flag=batch["market_flag"])
    assert logits.shape == (4, 3)
    logits.sum().backward()
    assert model.poly_proj[0].weight.grad is not None
    assert model.input_proj[0].weight.grad is not None
    assert model.head.weight.grad is not None
    assert model.head_crypto_weight.grad is not None

    # End-to-end streaming train on CPU
    y = rng.choice([-1, 0, 1], size=len(days)).astype(np.int64)
    inner = Inner(fit=np.arange(0, 28), val=np.arange(28, 36), cal=np.arange(36, 44))
    ms = _tiny_ms(max_epochs=3, patience=2)
    plan = DevicePlan("cpu", None, False, False)
    fitted = train_streaming_one(
        lambda: VotePolymarket(ds.in_dim, cfg, dropout=0.0, poly_dim=ds.poly_dim),
        ds,
        y,
        inner,
        ms,
        plan,
        seed=0,
        batch_size=8,
    )
    probs = fitted.predict_for(ds, inner.cal, batch_size=8)
    assert probs.shape == (8, 3) and np.all(np.isfinite(probs))


# ---------------------------------------------------------------- Fix 4: CNN1 flat-prior collapse
def test_fix4_cnn1_balanced_weights_directional_loss_and_eval_metrics() -> None:
    """Balanced class weights (fit-only) + directional BCE prevent flat-prior collapse."""
    # Imbalanced 84% flat, 8% down, 8% up
    y_fit = np.array([-1] * 8 + [0] * 84 + [1] * 8, dtype=np.int64)
    w = compute_balanced_class_weights(y_fit)
    assert w.shape == (3,) and w.dtype == np.float32
    assert w[0] > w[1] * 8.0 and w[2] > w[1] * 8.0
    assert np.isclose(w[0], w[2])

    # cnn1_vote_loss handles mixed and all-flat micro-batches cleanly
    logits = torch.randn(6, 3, requires_grad=True)
    y_mixed = torch.tensor([0, 1, 1, 2, 1, 0], dtype=torch.int64)
    loss_m = cnn1_vote_loss(
        logits, y_mixed, class_weights=torch.from_numpy(w), directional_loss_weight=0.5
    )
    assert torch.isfinite(loss_m)
    loss_m.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    logits_flat = torch.randn(4, 3, requires_grad=True)
    loss_flat = cnn1_vote_loss(
        logits_flat,
        torch.ones(4, dtype=torch.int64),
        class_weights=torch.from_numpy(w),
        directional_loss_weight=0.5,
    )
    assert torch.isfinite(loss_flat)

    # End-to-end imbalanced CNN1 training with balanced + directional loss
    panel = _make_mixed_7day_panel(n_days=60, n_eq=3, n_cr=2, n_af=2, n_mf=2, seed=5)
    # Inject clear directional signal into market feature 0 on non-flat days
    days = np.arange(15, 60, dtype=np.int64)
    mkts = ["equity" if i % 2 == 0 else "crypto" for i in range(len(days))]
    y = np.zeros(len(days), dtype=np.int64)
    y[::6] = 1
    y[3::6] = -1
    for di, yi in zip(days, y, strict=True):
        if yi != 0:
            panel.adj_market[int(di), 0] = 5.0 * float(yi)

    ds = Cnn1VoteDataset(
        panel, days, mkts, window_days=8, row_mode="cross_section", return_dict=True
    )
    cfg = VoteCnn1Cfg(
        window_days=8,
        channels=[4, 8],
        kernel=3,
        pool=2,
        spp_levels=[1, 2],
        class_weight_mode="balanced",
        directional_loss_weight=0.5,
        micro_batch=8,
    )
    inner = Inner(fit=np.arange(0, 30), val=np.arange(30, 38), cal=np.arange(38, 45))
    ms = _tiny_ms(max_epochs=6, patience=4, seeds=1, batch_size=8)
    plan = DevicePlan("cpu", None, False, False)
    fits = train_cnn1_seeds(
        lambda: VoteCnn1(3, cfg, dropout=0.0),
        ds,
        y,
        inner,
        ms,
        plan,
        batch_size=8,
        class_weight_mode="balanced",
        directional_loss_weight=0.5,
    )
    probs = fits[0].predict_for(ds, inner.cal, batch_size=8)
    assert probs.shape == (len(inner.cal), 3) and np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # evaluate_oof_votes exposes flat_pred_rate and directional_accuracy
    metrics = evaluate_oof_votes(probs, y[inner.cal], [mkts[i] for i in inner.cal])
    assert "flat_pred_rate" in metrics["overall"]
    assert "directional_accuracy" in metrics["overall"]
    assert 0.0 <= metrics["overall"]["flat_pred_rate"] <= 1.0


# ---------------------------------------------------------------- Fix 5: Transformer means cache
def test_fix5_transformer_precomputes_daily_means_without_per_batch_asset_io() -> None:
    """TransformerVoteDataset must not read panel.raw_asset/adj_asset inside get_batch."""
    rng = np.random.default_rng(17)
    n_days, n_a, n_fa, n_fm = 25, 6, 4, 2
    t0 = datetime(2025, 1, 1, 23, 0, tzinfo=UTC)
    dates = np.array(
        [np.datetime64((t0 + timedelta(days=i)).replace(tzinfo=None), "ns") for i in range(n_days)]
    )
    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_a, n_fa)).astype(np.float32)
    adj_asset = (raw_asset + 0.2).astype(np.float32)
    raw_asset[2, :, 1] = np.nan
    adj_asset[2, :, 1] = np.nan
    raw_market = rng.normal(0.0, 1.0, size=(n_days, n_fm)).astype(np.float32)
    adj_market = (raw_market - 0.1).astype(np.float32)
    news_meta = np.zeros((n_days, n_a, 3), dtype=np.float32)

    panel = VotePanel(
        dates=dates,
        asset_ids=np.arange(1, n_a + 1, dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_fa)],
        market_features=[f"mf_{i}" for i in range(n_fm)],
        feature_families={},
        raw_asset=raw_asset,
        adj_asset=adj_asset,
        raw_market=raw_market,
        adj_market=adj_market,
        news_meta=news_meta,
    )

    means = precompute_daily_asset_means(panel)
    expected_raw = _nanmean_assets(raw_asset).T
    expected_adj = _nanmean_assets(adj_asset).T
    np.testing.assert_allclose(
        means["equity"][0], expected_raw, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(
        means["equity"][1], expected_adj, rtol=1e-6, atol=1e-6, equal_nan=True
    )

    ds = TransformerVoteDataset(
        panel,
        {10: DigestWordTokens.empty(), 20: DigestWordTokens.empty()},
        day_indices=[10, 20],
        markets=["equity", "crypto"],
        window_days=12,
        precomputed_asset_means=means,
    )

    class _NoTouchAssetCube:
        def __getitem__(self, _idx: Any) -> Any:
            raise AssertionError("get_batch must NOT read full raw_asset/adj_asset panel!")

    panel.raw_asset = _NoTouchAssetCube()  # type: ignore[assignment]
    panel.adj_asset = _NoTouchAssetCube()  # type: ignore[assignment]

    batch = ds.get_batch(np.array([0, 1]))
    assert batch["x"].shape == (2, n_fm + n_fa, 2, 12)
    # Row 1 (day 20, window 12 -> days 9..20) asset raw channel matches expected_raw[9:21].T
    np.testing.assert_allclose(
        batch["x"][1, n_fm:, 0, :].numpy(),
        expected_raw[9:21].T,
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


def test_panel_export_open_preserves_asset_classes(tmp_path: Path) -> None:
    """export_vote_panel / open_vote_panel round-trips asset_classes metadata cleanly."""
    panel = _make_mixed_7day_panel(n_days=10, n_eq=3, n_cr=2, n_af=2, n_mf=2)
    export_vote_panel(
        tmp_path,
        dates=panel.dates,
        asset_ids=panel.asset_ids,
        asset_features=panel.asset_features,
        market_features=panel.market_features,
        feature_families=panel.feature_families,
        raw_asset=panel.raw_asset,
        adj_asset=panel.adj_asset,
        raw_market=panel.raw_market,
        adj_market=panel.adj_market,
        news_meta=panel.news_meta,
        asset_classes=panel.asset_classes,
    )
    reopened = open_vote_panel(tmp_path)
    assert reopened.asset_classes == ["equity", "equity", "equity", "crypto", "crypto"]
    del reopened
    gc.collect()


# ------------------------------------------------ Regression fixes: pre-Wave-4 & late-start crypto
def test_build_model_from_meta_pre_wave4_mlp_and_polymarket() -> None:
    """Pre-Wave-4 vote_mlp@1 and vote_polymarket@1 lack separate_market_heads/input_mode."""
    from qt.models.votes.job import _build_model_from_meta

    legacy_mlp_cfg = {
        "hidden": 16,
        "layers": 2,
        "window_days": 5,
        "micro_batch": 8,
    }
    legacy_mlp_meta: dict[str, Any] = {
        "in_dim": 24,
        "cfg": legacy_mlp_cfg,
    }
    legacy_mlp = _build_model_from_meta("mlp", legacy_mlp_meta)
    assert isinstance(legacy_mlp, VoteMlp)
    assert legacy_mlp.separate_market_heads is False
    # Verify a pre-Wave-4 state_dict loads cleanly without missing/unexpected keys.
    ref_mlp = VoteMlp(
        24,
        VoteMlpCfg(
            hidden=16,
            layers=2,
            window_days=5,
            micro_batch=8,
            separate_market_heads=False,
        ),
        dropout=0.0,
    )
    legacy_mlp.load_state_dict(ref_mlp.state_dict())
    # Ensure input meta["cfg"] dict was not mutated in place.
    assert "separate_market_heads" not in legacy_mlp_cfg

    legacy_poly_cfg = {
        "hidden": 16,
        "layers": 2,
        "window_days": 5,
        "min_months": 0,
        "micro_batch": 8,
    }
    legacy_poly_meta: dict[str, Any] = {
        "in_dim": 24,
        "poly_dim": 6,
        "cfg": legacy_poly_cfg,
    }
    legacy_poly = _build_model_from_meta("polymarket", legacy_poly_meta)
    assert isinstance(legacy_poly, VotePolymarket)
    assert legacy_poly.separate_market_heads is False
    ref_poly = VotePolymarket(
        24,
        VotePolymarketCfg(
            hidden=16,
            layers=2,
            window_days=5,
            min_months=0,
            micro_batch=8,
            separate_market_heads=False,
        ),
        dropout=0.0,
        poly_dim=6,
    )
    legacy_poly.load_state_dict(ref_poly.state_dict())

    # Wave 4 metadata with explicit separate_market_heads=True still builds dual heads.
    w4_meta: dict[str, Any] = {
        "in_dim": 24,
        "separate_market_heads": True,
        "input_mode": "cross_section",
        "cfg": legacy_mlp_cfg,
    }
    w4_mlp = _build_model_from_meta("mlp", w4_meta)
    assert isinstance(w4_mlp, VoteMlp)
    assert w4_mlp.separate_market_heads is True


def test_market_asset_mask_fallback_detects_late_starting_crypto() -> None:
    """Fallback weekend sampling detects crypto assets starting after the first 32 weekends."""
    n_days = 400  # ~114 weekend days; first 32 weekends end around day ~112
    n_eq, n_cr, n_af, n_mf = 3, 2, 2, 1
    start = datetime(2020, 1, 1, 23, 0, tzinfo=UTC)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    np_dates = np.array(
        [np.datetime64(d.replace(tzinfo=None), "ns") for d in dates], dtype="datetime64[ns]"
    )
    raw_asset = np.full((n_days, n_eq + n_cr, n_af), np.nan, dtype=np.float32)
    for t, dt in enumerate(dates):
        if dt.weekday() < 5:
            raw_asset[t, :n_eq, :] = 1.0
        # Crypto asset 0 starts at day 200; crypto asset 1 at day 350 (both after wknd[:32]).
        if t >= 200:
            raw_asset[t, n_eq, :] = -1.0
        if t >= 350:
            raw_asset[t, n_eq + 1, :] = -2.0

    panel = VotePanel(
        dates=np_dates,
        asset_ids=np.arange(1, n_eq + n_cr + 1, dtype=np.int64),
        asset_features=[f"af_{i}" for i in range(n_af)],
        market_features=["mf_0"],
        feature_families={},
        raw_asset=raw_asset,
        adj_asset=raw_asset.copy(),
        raw_market=np.zeros((n_days, n_mf), dtype=np.float32),
        adj_market=np.zeros((n_days, n_mf), dtype=np.float32),
        news_meta=np.zeros((n_days, n_eq + n_cr, 3), dtype=np.float32),
        asset_classes=None,
    )

    assert panel.market_asset_mask("crypto").tolist() == [False, False, False, True, True]
    assert panel.market_asset_mask("equity").tolist() == [True, True, True, False, False]
    sessions = panel.equity_session_indices()
    assert all(pd.Timestamp(panel.dates[int(s)]).weekday() < 5 for s in sessions)
