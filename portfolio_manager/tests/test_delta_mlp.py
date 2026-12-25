"""Unit tests for ``delta_mlp`` static-feature zeroing, 5x robust-std clamping, and shapes."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qt.common import config
from qt.common.paths import REPO_ROOT
from qt.models.delta_mlp.data import (
    DeltaMlpDataset,
    DigestRow,
    compute_day_delta_targets,
    digest_vector_dim,
    is_mutable_delta_feature,
    mutable_delta_feature_mask,
)
from qt.models.delta_mlp.job import (
    LoadedDeltaMlp,
    _predict_day_article_deltas,
    load_registered_delta_mlp,
)
from qt.models.delta_mlp.model import DeltaMlp
from qt.models.llm.infer import (
    DELTA_MAX_ROBUST_SIGMA,
    aggregate_day_deltas,
    apply_delta_to_panel,
)


def test_mutable_delta_feature_mask_blocks_static_fundamental_and_illiquidity_features() -> None:
    blocked = [
        "history_days",
        "hist_ok_21",
        "hist_ok_252",
        "amihud_21d",
        "amihud_21d_tsz252",
        "amihud_21d_xs",
        "ou_halflife_126d",
        "ou_halflife_126d_xs",
        "hurst_vr_126d",
        "earn_surprise_last",
        "earn_days_next",
        "earn_date_approx",
        "earnings_yield",
        "earnings_yield@v2",
        "fcf_yield",
        "fcf_margin",
        "ebitda_ev",
        "eps_yoy",
        "revenue_yoy",
        "roic",
        "gm_stability",
        "net_debt_ebitda",
        "mcap",
        "market_cap_usd",
        "quality_rank",
        "comp_quality",
        "value_rank",
        "comp_value",
        "comp_growth",
        "comp_low_vol",
        "beta_63d",
        "beta_252d_xs",
        "dsr_baa10y",
        "cpi_days_next",
        "fomc_days_next",
        "quad_goldilocks",
    ]
    allowed = [
        "ret_1d",
        "ret_5d_xs",
        "ret_21d_tsz252",
        "mom_12_1",
        "comp_momentum",
        "rsi_14",
        "atr_14_pct",
        "rvol_21d",
        "rvol_63d_xs",
        "gk_vol_21d",
        "vol_z_21d",
        "mr_z_63d",
        "bb_pctb_20",
        "macd_hist_p",
        "p_sma200",
        "corr_spy_63d",
        "vix_z252",
        "stress_score",
    ]
    for name in blocked:
        assert not is_mutable_delta_feature(name), f"expected {name} to be immutable"
    for name in allowed:
        assert is_mutable_delta_feature(name), f"expected {name} to be mutable"

    mask = mutable_delta_feature_mask(["history_days", "ret_1d", "amihud_21d", "rsi_14"])
    assert mask.tolist() == [False, True, False, True]


def test_delta_mlp_inference_zeros_static_features_with_unchanged_tensor_shapes() -> None:
    settings = config.load()
    cfg = settings.config.models.delta_mlp
    events = list(settings.config.models.llm.events)
    af_keys = [
        ("history_days", 1),
        ("amihud_21d", 1),
        ("ou_halflife_126d", 1),
        ("earn_surprise_last", 1),
        ("fcf_yield", 2),
        ("net_debt_ebitda", 1),
        ("beta_252d", 1),
        ("ret_1d", 1),
        ("rsi_14", 1),
        ("rvol_21d", 1),
    ]
    mf_keys = [("dsr_dgs10", 1), ("fomc_days_next", 1), ("vix_z252", 1)]
    n_a = 10
    n_af = len(af_keys)
    n_mf = len(mf_keys)
    dig_dim = digest_vector_dim(events, cfg.keyword_hash_dim)

    torch.manual_seed(11)
    model = DeltaMlp(
        n_asset_features=n_af,
        n_market_features=n_mf,
        digest_in_dim=dig_dim,
        cfg=cfg,
        dropout=0.0,
    ).eval()
    # Force strong non-zero bias on every output unit so raw head outputs are guaranteed non-zero.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05)

    loaded = LoadedDeltaMlp(
        model=model,
        cfg=cfg,
        asset_ids=list(range(1, n_a + 1)),
        asset_tickers=[f"EQ{i}" for i in range(n_a)],
        asset_feature_keys=af_keys,
        market_feature_keys=mf_keys,
        events=events,
        asset_mean=np.zeros((n_af,), dtype=np.float32),
        asset_std=np.array(
            [1000.0, 900_000.0, 80.0, 25.0, 0.5, 4.0, 0.4, 0.02, 12.0, 0.10], dtype=np.float32
        ),
        market_mean=np.zeros((n_mf,), dtype=np.float32),
        market_std=np.array([15.0, 10.0, 1.0], dtype=np.float32),
        device=torch.device("cpu"),
        llm_model="moe_test",
        llm_version=1,
    )

    rng = np.random.default_rng(42)
    raw_a = np.column_stack(
        [
            np.arange(500, 500 + n_a, dtype=np.float32),  # history_days
            rng.uniform(0.1, 2.0, size=n_a).astype(np.float32),  # amihud_21d
            rng.uniform(20.0, 60.0, size=n_a).astype(np.float32),  # ou_halflife_126d
            rng.uniform(-5.0, 10.0, size=n_a).astype(np.float32),  # earn_surprise_last
            rng.uniform(0.01, 0.08, size=n_a).astype(np.float32),  # fcf_yield
            rng.uniform(0.5, 3.0, size=n_a).astype(np.float32),  # net_debt_ebitda
            rng.uniform(0.7, 1.3, size=n_a).astype(np.float32),  # beta_252d
            rng.normal(0.0, 0.015, size=n_a).astype(np.float32),  # ret_1d
            rng.uniform(35.0, 65.0, size=n_a).astype(np.float32),  # rsi_14
            rng.uniform(0.15, 0.35, size=n_a).astype(np.float32),  # rvol_21d
        ]
    )
    raw_m = np.array([3.0, 12.0, 0.4], dtype=np.float32)

    digests = [
        DigestRow(
            article_id=101,
            released_at=datetime(2026, 12, 22, 20, 0, tzinfo=UTC),
            day_idx=0,
            tickers=("EQ0", "EQ1"),
            keywords=("earnings", "beat"),
            sentiment=0.85,
            event_type=events[0],
        )
    ]

    art_ids, per_a, per_m = _predict_day_article_deltas(loaded, raw_a, raw_m, digests)
    assert art_ids == [101]
    assert per_a.shape == (1, n_a, n_af)
    assert per_m.shape == (1, n_mf)

    # First 7 asset columns are immutable -> strictly 0.0; dynamic columns [7, 8, 9] can move.
    assert np.all(per_a[:, :, :7] == 0.0)
    assert np.any(np.abs(per_a[:, :, 7:]) > 0.0)
    assert np.all(per_m[:, :2] == 0.0)
    assert np.any(np.abs(per_m[:, 2:]) > 0.0)

    res = aggregate_day_deltas(
        art_ids,
        per_a,
        per_m,
        delta_clip=cfg.delta_clip,
        delta_top_frac=cfg.delta_top_frac,
        catalyst_top_frac=cfg.catalyst_top_frac,
        risk_article_share=cfg.risk_article_share,
    )
    adj_a = apply_delta_to_panel(
        raw_a,
        res.asset_delta,
        feature_std=loaded.asset_std,
        feature_names=[k[0] for k in af_keys],
    )
    adj_m = apply_delta_to_panel(
        raw_m,
        res.market_delta,
        feature_std=loaded.market_std,
        feature_names=[k[0] for k in mf_keys],
    )
    # Static/structural/fundamental features are 100% identical to raw values.
    np.testing.assert_array_equal(adj_a[:, :7], raw_a[:, :7].astype(np.float64))
    np.testing.assert_array_equal(adj_m[:2], raw_m[:2].astype(np.float64))


def test_apply_delta_to_panel_clamps_outliers_to_5x_cross_sectional_robust_std() -> None:
    rng = np.random.default_rng(7)
    n_assets = 60
    # Feature 0: dynamic ret_1d with cross-sectional sigma ~ 0.01, but corrupted training std=500.
    # Feature 1: dynamic rvol_21d with normal training std=0.02 (well inside 5x robust std).
    # Feature 2: static history_days with huge training std=1000 -> zeroed completely.
    col_ret = rng.normal(0.0, 0.01, size=n_assets)
    col_ret[0] = np.nan  # NaN must stay NaN
    col_vol = np.linspace(0.10, 0.40, n_assets)
    col_hist = np.arange(1000, 1000 + n_assets, dtype=np.float64)
    raw = np.column_stack([col_ret, col_vol, col_hist])

    delta = np.zeros_like(raw)
    delta[1, :] = 1.0
    delta[2, :] = -1.0
    delta[0, :] = 1.0  # on NaN entry

    corrupted_std = np.array([500.0, 0.02, 1000.0], dtype=np.float64)
    fnames = ["ret_1d", "rvol_21d", "history_days"]

    adj = apply_delta_to_panel(
        raw,
        delta,
        feature_std=corrupted_std,
        feature_names=fnames,
    )

    assert np.isnan(adj[0, 0])
    # Compute exact day cross-sectional robust std on finite ret_1d values.
    fin_ret = col_ret[np.isfinite(col_ret)]
    q25, q75 = np.percentile(fin_ret, [25.0, 75.0])
    robust_std = (q75 - q25) / 1.3489795003921634
    expected_cap = DELTA_MAX_ROBUST_SIGMA * robust_std

    assert (adj[1, 0] - raw[1, 0]) == pytest.approx(expected_cap, rel=1e-9)
    assert (adj[2, 0] - raw[2, 0]) == pytest.approx(-expected_cap, rel=1e-9)
    # Normal scale delta (+0.02 on rvol_21d where robust_std ~ 0.114 -> 5x ~ 0.57) is unclamped.
    assert (adj[1, 1] - raw[1, 1]) == pytest.approx(0.02, rel=1e-9)
    # Static history_days is untouched.
    np.testing.assert_array_equal(adj[:, 2], raw[:, 2])


def test_compute_day_delta_targets_masks_static_features_preserving_shapes() -> None:
    raw_asset = np.array(
        [
            [[100.0, 1.5, 0.01], [200.0, 2.5, -0.02]],
            [[101.0, 999.0, 0.03], [201.0, 888.0, -0.01]],
        ],
        dtype=np.float32,
    )
    raw_market = np.array([[5.0, 0.2], [6.0, 0.5]], dtype=np.float32)
    panel = SimpleNamespace(
        n_days=2,
        n_assets=2,
        n_asset_features=3,
        n_market_features=2,
        raw_asset=raw_asset,
        raw_market=raw_market,
        asset_features=("history_days", "amihud_21d", "ret_1d"),
        market_features=("dsr_dgs10", "vix_z252"),
    )
    a_mean = np.zeros((3,), dtype=np.float32)
    a_std = np.ones((3,), dtype=np.float32)
    m_mean = np.zeros((2,), dtype=np.float32)
    m_std = np.ones((2,), dtype=np.float32)

    tgt_a, tgt_m = compute_day_delta_targets(panel, 0, a_std, m_std)
    assert tgt_a.shape == (2, 3)
    assert tgt_m.shape == (2,)
    assert np.all(np.isnan(tgt_a[:, 0])) and np.all(np.isnan(tgt_a[:, 1]))
    assert np.all(np.isfinite(tgt_a[:, 2]))
    assert np.isnan(tgt_m[0]) and np.isfinite(tgt_m[1])

    sample = DigestRow(
        article_id=1,
        released_at=datetime(2025, 6, 1, 20, 0, tzinfo=UTC),
        day_idx=0,
        tickers=("AAPL",),
        keywords=("beat",),
        sentiment=0.5,
        event_type="earnings",
    )
    ds = DeltaMlpDataset(
        [sample], panel, ["AAPL", "MSFT"], ["earnings", "other"], 16, a_mean, a_std, m_mean, m_std
    )
    in_a, in_m, ment, dig, ds_tgt_a, ds_tgt_m = ds[0]
    assert in_a.shape == (2, 3) and ds_tgt_a.shape == (2, 3)
    assert in_m.shape == (2,) and ds_tgt_m.shape == (2,)
    assert torch.isnan(ds_tgt_a[:, :2]).all() and torch.isfinite(ds_tgt_a[:, 2]).all()


def test_active_delta_mlp_v1_checkpoint_compatibility() -> None:
    ckpt = REPO_ROOT / "models" / "delta_mlp" / "1" / "weights.pt"
    if not ckpt.exists():
        pytest.skip("models/delta_mlp/1 checkpoint not present on disk")

    loaded = load_registered_delta_mlp("delta_mlp", 1, gpu=None)
    n_a = len(loaded.asset_ids)
    n_af = len(loaded.asset_feature_keys)
    n_mf = len(loaded.market_feature_keys)
    fnames = [k[0] for k in loaded.asset_feature_keys]

    for must_have in ("history_days", "amihud_21d", "ou_halflife_126d", "earn_surprise_last"):
        assert must_have in fnames

    rng = np.random.default_rng(123)
    raw_a = rng.normal(0.0, 1.0, size=(n_a, n_af)).astype(np.float32)
    raw_m = rng.normal(0.0, 1.0, size=(n_mf,)).astype(np.float32)
    dig = DigestRow(
        article_id=999,
        released_at=datetime(2026, 12, 22, 21, 0, tzinfo=UTC),
        day_idx=0,
        tickers=(loaded.asset_tickers[0],),
        keywords=("guidance",),
        sentiment=-0.7,
        event_type=loaded.events[0],
    )
    art_ids, per_a, per_m = _predict_day_article_deltas(loaded, raw_a, raw_m, [dig])
    res = aggregate_day_deltas(
        art_ids,
        per_a,
        per_m,
        delta_clip=loaded.cfg.delta_clip,
        delta_top_frac=loaded.cfg.delta_top_frac,
        catalyst_top_frac=loaded.cfg.catalyst_top_frac,
        risk_article_share=loaded.cfg.risk_article_share,
    )
    adj_a = apply_delta_to_panel(
        raw_a, res.asset_delta, feature_std=loaded.asset_std, feature_names=fnames
    )

    for static_name in ("history_days", "amihud_21d", "ou_halflife_126d", "earn_surprise_last"):
        j = fnames.index(static_name)
        assert np.all(res.asset_delta[:, j] == 0.0)
        np.testing.assert_array_equal(adj_a[:, j], raw_a[:, j].astype(np.float64))
