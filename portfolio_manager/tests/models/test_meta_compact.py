"""EXP-026 Meta compact feature expansion, adj-delta, drop_vote_slots, and persistence tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from qt.common.config import (
    CpcvCfg,
    HoldoutCfg,
    MetaModelCfg,
    ModelDefaults,
    ModelSettings,
    ValidationCfg,
    WalkForwardCfg,
)
from qt.models import registry
from qt.models.meta.data import (
    N_ASSET_CLASSES,
    NEUTRAL_VOTE,
    VOTE_FEATURES_PER_MARKET,
    AssetInfo,
    AssetLabelRow,
    MetaDayDataset,
    MetaScaler,
    RegimeRow,
    VoteRow,
    build_day_sample,
    build_meta_dataset,
    compact_asset_feature_names,
    meta_feature_dim,
    select_compact_asset_feature_indices,
)
from qt.models.meta.job import (
    META_MODEL_NAME,
    FittedMetaSeed,
    IsotonicCalibrator,
    fit_meta,
    load_meta_artifacts,
    score_day,
)
from qt.models.meta.model import MetaLearner
from qt.models.slots import MARKETS, VOTE_SLOTS
from qt.models.train.device import DevicePlan
from qt.models.votes.data import VotePanel

CPU_PLAN = DevicePlan(device="cpu", autocast=None, compile=False, fused_adamw=False)


def _meta_cfg(**overrides) -> MetaModelCfg:
    base = dict(
        layers=2,
        heads=2,
        d=16,
        activation="relu",
        huber_delta=0.5,
        include_regime=True,
        include_portfolio_weight=False,
        screened_only_equities=True,
        crypto_bypass_screen=True,
        micro_batch=8,
    )
    base.update(overrides)
    return MetaModelCfg(**base)


def _make_panel(
    n_days: int = 80,
    n_assets: int = 4,
    start: datetime | None = None,
) -> tuple[VotePanel, dict[int, AssetInfo], list[datetime]]:
    rng = np.random.default_rng(77)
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
        "rvol_21d",
        "custom_ret",  # not in COMPACT_ASSET_FEATURES, but in COMPACT_ASSET_FAMILIES
        "ret_1d_xs",
        "ret_1d_xs_sec",
        "custom_ret_xs",
        "custom_ret_xs_sec",
        "ret_1d_tsz252",
        "ret_1d_tsz252_xs",
        "hist_ok_252",
        "hist_ok_252_xs",
        "hist_ok_252_xs_sec",
    ]
    feature_families = {
        "ret_1d": "price_returns",
        "rvol_21d": "price_vol",
        "custom_ret": "price_returns",
        "ret_1d_xs": "xs_rank",
        "ret_1d_xs_sec": "xs_sector_rank",
        "custom_ret_xs": "xs_rank",
        "custom_ret_xs_sec": "xs_sector_rank",
        "ret_1d_tsz252": "asset_ts_z",
        "ret_1d_tsz252_xs": "xs_rank",
        "hist_ok_252": "masks",
        "hist_ok_252_xs": "xs_rank",
        "hist_ok_252_xs_sec": "xs_sector_rank",
    }
    market_features = ["mkt_0", "mkt_1"]
    fa = len(asset_features)
    fm = len(market_features)
    asset_ids = np.arange(1, n_assets + 1, dtype=np.int64)

    raw_asset = rng.normal(0.0, 1.0, size=(n_days, n_assets, fa)).astype(np.float32)
    adj_asset = raw_asset + rng.normal(0.0, 0.25, size=(n_days, n_assets, fa)).astype(np.float32)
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
    classes = ["equity", "equity", "etf", "crypto"]
    tickers = ["AAPL", "MSFT", "SPY", "BTC/USD"]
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
                dropout=0.1,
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


def test_select_compact_asset_feature_indices_include_xs_toggle():
    panel, _, _ = _make_panel(n_days=5, n_assets=4)

    idx_no_xs = select_compact_asset_feature_indices(panel, include_xs=False)
    names_no_xs = [panel.asset_features[i] for i in idx_no_xs]
    assert names_no_xs == ["ret_1d", "rvol_21d", "custom_ret"]

    # Default matches include_xs=False
    assert select_compact_asset_feature_indices(panel) == idx_no_xs

    idx_xs = select_compact_asset_feature_indices(panel, include_xs=True)
    names_xs = [panel.asset_features[i] for i in idx_xs]
    assert names_xs == [
        "ret_1d",
        "rvol_21d",
        "custom_ret",
        "ret_1d_xs",
        "ret_1d_xs_sec",
        "custom_ret_xs",
        "custom_ret_xs_sec",
    ]
    # Non-compact families and _tsz252 derivatives must remain excluded
    assert "ret_1d_tsz252" not in names_xs
    assert "ret_1d_tsz252_xs" not in names_xs
    assert "hist_ok_252" not in names_xs
    assert "hist_ok_252_xs" not in names_xs
    assert "hist_ok_252_xs_sec" not in names_xs

    # compact_asset_feature_names appends __adj_delta suffix in exact order
    delta_names = compact_asset_feature_names(panel, include_xs=True, include_adj_delta=True)
    assert delta_names == names_xs + [f"{n}__adj_delta" for n in names_xs]


def test_compact_include_adj_delta_shape_values_and_nan_handling():
    panel, assets, asofs = _make_panel(n_days=6, n_assets=4)
    cfg = _meta_cfg()
    events = ["earnings", "other"]

    # Inject NaNs into raw_asset and adj_asset at day 2
    panel.raw_asset[2, 0, 0] = np.nan  # ret_1d raw is NaN
    panel.adj_asset[2, 1, 1] = np.nan  # rvol_21d adj is NaN
    panel.raw_asset[2, 2, 2] = np.nan  # custom_ret both NaN
    panel.adj_asset[2, 2, 2] = np.nan

    idx_no_xs = select_compact_asset_feature_indices(panel, include_xs=False)
    n_c = len(idx_no_xs)

    dim_base = meta_feature_dim(
        panel, cfg, len(events), compact_inputs=True, compact_include_adj_delta=False
    )
    dim_delta = meta_feature_dim(
        panel, cfg, len(events), compact_inputs=True, compact_include_adj_delta=True
    )
    assert dim_delta == dim_base + n_c

    s_base = build_day_sample(
        panel,
        2,
        asofs[2],
        assets,
        cfg,
        events=events,
        compact_inputs=True,
        compact_include_xs=False,
        compact_include_adj_delta=False,
    )
    s_delta = build_day_sample(
        panel,
        2,
        asofs[2],
        assets,
        cfg,
        events=events,
        compact_inputs=True,
        compact_include_xs=False,
        compact_include_adj_delta=True,
    )
    assert s_base.features.shape == (4, dim_base)
    assert s_delta.features.shape == (4, dim_delta)

    # First n_c cols match raw_asset[:, compact_idx]
    np.testing.assert_array_equal(s_delta.features[:, :n_c], s_base.features[:, :n_c])

    # Next n_c cols are exact adj - raw, with 0.0 wherever either side is NaN
    raw_sub = panel.raw_asset[2, :, :][:, idx_no_xs]
    adj_sub = panel.adj_asset[2, :, :][:, idx_no_xs]
    expected_delta = np.where(np.isfinite(adj_sub) & np.isfinite(raw_sub), adj_sub - raw_sub, 0.0)
    actual_delta = s_delta.features[:, n_c : 2 * n_c]
    np.testing.assert_allclose(actual_delta, expected_delta, atol=1e-6)
    assert np.all(np.isfinite(actual_delta))
    assert actual_delta[0, 0] == 0.0
    assert actual_delta[1, 1] == 0.0
    assert actual_delta[2, 2] == 0.0

    # Tail (news_meta + digest + votes + regime) matches base sample identically
    np.testing.assert_array_equal(s_delta.features[:, 2 * n_c :], s_base.features[:, n_c:])

    # Training dataset builder produces the exact same feature width when both flags enabled
    labels = _make_labels(asofs, panel.asset_ids)
    holdout = HoldoutCfg(start=date(2025, 1, 1), unlock=False)
    ds = build_meta_dataset(
        panel,
        assets,
        labels,
        [],
        cfg,
        holdout,
        events=events,
        compact_inputs=True,
        compact_include_xs=True,
        compact_include_adj_delta=True,
    )
    expected_xs_delta_dim = meta_feature_dim(
        panel,
        cfg,
        len(events),
        compact_inputs=True,
        compact_include_xs=True,
        compact_include_adj_delta=True,
    )
    assert ds.in_dim == expected_xs_delta_dim


def test_drop_vote_slots_masks_slots_in_train_and_inference():
    panel, assets, asofs = _make_panel(n_days=8, n_assets=4)
    cfg = _meta_cfg(include_regime=False)
    events = ["earnings", "other"]
    holdout = HoldoutCfg(start=date(2025, 1, 1), unlock=False)
    labels = _make_labels(asofs, panel.asset_ids)

    oof_votes: list[VoteRow] = []
    for ts in asofs:
        oof_votes.append(VoteRow("oof", ts, "mlp", "equity", 0.70, 0.15, 0.15, 0.80))
        oof_votes.append(VoteRow("oof", ts, "cnn1", "equity", 0.20, 0.20, 0.60, 0.25))
        oof_votes.append(VoteRow("oof", ts, "polymarket", "crypto", 0.85, 0.05, 0.10, 0.90))

    drop = ("cnn1", "polymarket")
    ds_train = build_meta_dataset(
        panel,
        assets,
        labels,
        oof_votes,
        cfg,
        holdout,
        events=events,
        drop_vote_slots=drop,
        compact_inputs=True,
    )

    votes_day2 = {(v.slot, v.market): v for v in oof_votes if v.asof == asofs[2]}
    s_infer = build_day_sample(
        panel,
        2,
        asofs[2],
        assets,
        cfg,
        votes_for_day=votes_day2,
        events=events,
        drop_vote_slots=drop,
        compact_inputs=True,
    )

    vote_dim = len(VOTE_SLOTS) * len(MARKETS) * VOTE_FEATURES_PER_MARKET
    train_votes = ds_train.samples[2].features[0, -vote_dim:]
    infer_votes = s_infer.features[0, -vote_dim:]
    np.testing.assert_array_equal(train_votes, infer_votes)

    # Verify dropped slots are NEUTRAL_VOTE and retained slot ('mlp', 'equity') has real vote
    for slot_i, slot in enumerate(VOTE_SLOTS):
        for mkt_i, mkt in enumerate(MARKETS):
            off = (slot_i * len(MARKETS) + mkt_i) * VOTE_FEATURES_PER_MARKET
            chunk = train_votes[off : off + VOTE_FEATURES_PER_MARKET]
            if slot == "mlp" and mkt == "equity":
                np.testing.assert_allclose(chunk, [0.70, 0.15, 0.15, 0.80, 1.0], atol=1e-6)
            else:
                np.testing.assert_allclose(chunk, NEUTRAL_VOTE, atol=1e-6)


def test_artifact_meta_persists_compact_flags_and_score_day_matches(tmp_path: Path):
    panel, assets, asofs = _make_panel(n_days=90, n_assets=4)
    labels = _make_labels(asofs, panel.asset_ids)
    events = ["earnings", "other"]
    val_cfg = _make_val_cfg(date(2024, 2, 15), date(2024, 6, 1))
    cfg_exp = _meta_cfg(
        include_regime=True,
        include_portfolio_weight=False,
        compact_include_xs=True,
        compact_include_adj_delta=True,
        drop_vote_slots=["cnn1", "polymarket"],
    )

    oof_votes = [
        VoteRow("oof", ts, "mlp", "equity", 0.65, 0.20, 0.15, 0.75) for ts in asofs
    ] + [
        VoteRow("oof", ts, "cnn1", "equity", 0.25, 0.25, 0.50, 0.30) for ts in asofs
    ]

    ds_compact = build_meta_dataset(
        panel,
        assets,
        labels,
        oof_votes,
        cfg_exp,
        val_cfg.holdout,
        events=events,
        compact_inputs=True,
    )

    fit_settings = MagicMock()
    fit_settings.config.models.meta = cfg_exp
    fit_settings.config.models.for_slot.return_value = _make_ms()
    fit_settings.config.validation = val_cfg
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
    model_dir = Path(res["model_dir"])
    saved_meta = json.loads((model_dir / "artifact_meta.json").read_text(encoding="utf-8"))
    assert saved_meta["compact_inputs"] is True
    assert saved_meta["compact_asset_features"] is True
    assert saved_meta["compact_include_xs"] is True
    assert saved_meta["compact_include_adj_delta"] is True
    assert saved_meta["drop_vote_slots"] == ["cnn1", "polymarket"]
    assert saved_meta["in_dim"] == ds_compact.in_dim

    # Score live day from the saved artifact directory — must build exact matching in_dim & mask
    live_votes = [
        VoteRow("live", asofs[10], "mlp", "equity", 0.65, 0.20, 0.15, 0.75),
        VoteRow("live", asofs[10], "cnn1", "equity", 0.10, 0.10, 0.80, 0.15),
    ]
    fake_conn = MagicMock()
    captured: dict[str, pd.DataFrame] = {}

    def _capture_write(_conn, _run_id, _asof, _name, _ver, df):
        captured["df"] = df.copy()

    with (
        patch("qt.models.meta.job.load_assets_info", return_value=assets),
        patch("qt.models.meta.job.load_live_votes", return_value=live_votes),
        patch("qt.models.meta.job.load_universe_weekly", return_value={}),
        patch(
            "qt.models.meta.job.load_regime_rows",
            return_value=[RegimeRow(asofs[10], 0.7, 0.2, 0.1, "goldilocks")],
        ),
        patch("qt.models.meta.job.load_digest_events", return_value=[]),
        patch("qt.models.meta.job.write_meta_scores", side_effect=_capture_write),
        patch(
            "qt.models.meta.job.load_meta_scores",
            side_effect=lambda *a, **kw: captured["df"],
        ),
    ):
        scored = score_day(
            fake_conn,
            fit_settings,
            META_MODEL_NAME,
            int(res["version"]),
            "run_exp026",
            asofs[10],
            root=tmp_path,
            panel=panel,
        )
    assert len(scored) == 4
    assert np.all(np.isfinite(scored["s"].to_numpy()))
    assert np.all(np.isfinite(scored["c"].to_numpy()))


def test_legacy_artifact_meta_without_new_keys_defaults_safely(tmp_path: Path):
    """Older checkpoints lacking new compact/drop keys default safely at inference."""
    panel, assets, asofs = _make_panel(n_days=10, n_assets=4)
    cfg = _meta_cfg(include_regime=True, include_portfolio_weight=False)
    events = ["earnings", "other"]

    s_old = build_day_sample(
        panel,
        3,
        asofs[3],
        assets,
        cfg,
        events=events,
        compact_inputs=True,
        compact_include_xs=False,
        compact_include_adj_delta=False,
    )
    old_dim = s_old.features.shape[1]
    scaler = MetaScaler.fit_days(MetaDayDataset([s_old]), np.array([0], dtype=np.int64))
    net = MetaLearner(in_dim=old_dim, cfg=cfg, n_asset_classes=N_ASSET_CLASSES, dropout=0.0)
    seed = FittedMetaSeed(model=net, scaler=scaler, best_epoch=1, best_val_loss=0.1)
    cal = IsotonicCalibrator.fit(np.array([-1.0, 1.0]), np.array([-1, 1]))

    model_dir = registry.model_dir(META_MODEL_NAME, 1, tmp_path)
    seed.save(model_dir / "seed_0")
    cal.save(model_dir / "isotonic.npz")
    legacy_meta = {
        "slot": "meta",
        "model": META_MODEL_NAME,
        "version": 1,
        "in_dim": old_dim,
        "n_asset_classes": N_ASSET_CLASSES,
        "n_seeds": 1,
        "dropout": 0.0,
        "cfg": cfg.model_dump(mode="json"),
        "compact_inputs": True,
        "compact_asset_features": True,
        "events": events,
        # Intentionally omit compact_include_xs, compact_include_adj_delta, drop_vote_slots
    }
    (model_dir / "artifact_meta.json").write_text(json.dumps(legacy_meta), encoding="utf-8")

    _, _, loaded_meta = load_meta_artifacts(model_dir)
    assert loaded_meta["compact_include_xs"] is False
    assert loaded_meta["compact_include_adj_delta"] is False
    assert loaded_meta["drop_vote_slots"] == []

    fake_conn = MagicMock()
    fake_settings = MagicMock()
    fake_settings.config.models.llm.events = events
    captured: dict[str, pd.DataFrame] = {}

    def _capture_write(_conn, _run_id, _asof, _name, _ver, df):
        captured["df"] = df.copy()

    with (
        patch("qt.models.meta.job.load_assets_info", return_value=assets),
        patch("qt.models.meta.job.load_live_votes", return_value=[]),
        patch("qt.models.meta.job.load_universe_weekly", return_value={}),
        patch("qt.models.meta.job.load_regime_rows", return_value=[]),
        patch("qt.models.meta.job.load_digest_events", return_value=[]),
        patch("qt.models.meta.job.write_meta_scores", side_effect=_capture_write),
        patch(
            "qt.models.meta.job.load_meta_scores",
            side_effect=lambda *a, **kw: captured["df"],
        ),
    ):
        scored = score_day(
            fake_conn,
            fake_settings,
            META_MODEL_NAME,
            1,
            "run_legacy_compat",
            asofs[3],
            root=tmp_path,
            panel=panel,
        )
    assert len(scored) == 4
    assert np.all(np.isfinite(scored["s"].to_numpy()))
