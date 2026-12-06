"""Tests for Phase 9 Step 2: streaming trainer, VotePanel, OOF evaluator, and per-slot dispatch."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pytest
import torch
from torch import nn

from qt.common.config import load
from qt.models import registry, slots
from qt.models.train.device import DevicePlan
from qt.models.train.resources import ResourceError
from qt.models.train.scaler import Scaler
from qt.models.train.split import Inner
from qt.models.train.streaming import (
    StreamingScaler,
    predict_streaming_ensemble,
    train_streaming_one,
    train_streaming_seeds,
)
from qt.models.votes import clear_vote_runners, register_vote_runner
from qt.models.votes.data import export_vote_panel, open_vote_panel
from qt.models.votes.eval import evaluate_oof_votes, write_live_votes, write_oof_votes


class _ArrayDataset:
    def __init__(self, x: np.ndarray) -> None:
        self.x = x

    def __len__(self) -> int:
        return int(len(self.x))

    def get_batch(self, indices: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(self.x[indices], dtype=torch.float32)


def test_votes_config_loads_d083_values() -> None:
    cfg = load().config.models.votes
    assert cfg.mlp.window_days == 5 and cfg.mlp.layers == 6 and cfg.mlp.hidden == 256
    assert cfg.mlp.activation == "tanh" and not cfg.mlp.skip_connections
    assert cfg.cnn1.window_days == 32 and cfg.cnn1.spp_levels == [1, 2, 4] and cfg.cnn1.use_spp
    assert cfg.transformer.layers == 8 and cfg.transformer.heads == 4 and cfg.transformer.d == 256
    assert cfg.cnn2.window_days == 5 and cfg.cnn2.include_crypto_rows
    assert cfg.polymarket.window_days == 5 and cfg.polymarket.min_months == 6


def test_streaming_scaler_matches_dense_and_no_leak() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(3.0, 2.5, size=(60, 12)).astype(np.float32)
    x[5, 2] = np.nan
    x[:, 7] = 4.0  # constant column -> std = 1.0

    fit_idx = np.arange(0, 40)
    ds = _ArrayDataset(x)
    s_stream = StreamingScaler.fit_batches(ds, fit_idx, batch_size=7)
    s_dense = Scaler.fit(x[fit_idx])
    np.testing.assert_allclose(s_stream.mean, s_dense.mean, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s_stream.std, s_dense.std, rtol=1e-5, atol=1e-5)

    # Leak test: corrupt rows outside fit_idx -> scaler is unchanged
    x2 = x.copy()
    x2[40:] = 99999.0
    s_stream2 = StreamingScaler.fit_batches(_ArrayDataset(x2), fit_idx, batch_size=7)
    np.testing.assert_array_equal(s_stream.mean, s_stream2.mean)
    np.testing.assert_array_equal(s_stream.std, s_stream2.std)


def test_streaming_trainer_learns_and_respects_blackout() -> None:
    rng = np.random.default_rng(42)
    n, f = 180, 6
    x = rng.normal(size=(n, f)).astype(np.float32)
    score = x[:, 0] - 0.8 * x[:, 1]
    y = np.where(score > 0.4, 1, np.where(score < -0.4, -1, 0)).astype(np.int64)
    inner = Inner(fit=np.arange(0, 120), val=np.arange(120, 150), cal=np.arange(150, 180))
    ds = _ArrayDataset(x)
    settings = load()
    ms = settings.config.models.for_slot("mlp").model_copy(
        update={"max_epochs": 15, "patience": 5, "seeds": 2, "lr": 1e-2}
    )
    plan = DevicePlan(device="cpu", autocast=False, fused_adamw=False, compile=False)

    fits = train_streaming_seeds(
        lambda: nn.Sequential(nn.Linear(f, 16), nn.Tanh(), nn.Linear(16, 3)),
        ds,
        y,
        inner,
        ms,
        plan,
        batch_size=16,
    )
    assert len(fits) == 2
    probs = predict_streaming_ensemble(fits, ds, inner.cal, batch_size=16)
    assert probs.shape == (30, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    acc = float((np.argmax(probs, axis=1) == (y[inner.cal] + 1)).mean())
    assert acc > 0.65

    # Blackout guard: 18:30 ET = 23:30 UTC in December -> must raise ResourceError
    blackout_utc = datetime(2026, 12, 4, 23, 30, tzinfo=UTC)
    with pytest.raises(ResourceError, match="blackout"):
        train_streaming_one(
            lambda: nn.Linear(f, 3),
            ds,
            y,
            inner,
            ms,
            plan,
            seed=0,
            batch_size=16,
            resources_cfg=settings.config.models.resources,
            clock=lambda: blackout_utc,
        )


def test_vote_panel_export_open_pit_and_window(tmp_path: Path) -> None:
    t0 = datetime(2025, 1, 1, 23, 0, tzinfo=UTC)
    dates = [t0 + timedelta(days=i) for i in range(6)]
    raw_a = np.arange(6 * 3 * 2, dtype=np.float32).reshape(6, 3, 2)
    adj_a = raw_a + 0.5
    raw_m = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
    adj_m = raw_m + 0.25
    news_m = np.zeros((6, 3, 3), dtype=np.float32)

    export_vote_panel(
        tmp_path,
        dates=dates,
        asset_ids=[10, 20, 30],
        asset_features=["f1", "f2"],
        market_features=["m1", "m2", "m3", "m4"],
        feature_families={"f1": "returns", "f2": "vol"},
        raw_asset=raw_a,
        adj_asset=adj_a,
        raw_market=raw_m,
        adj_market=adj_m,
        news_meta=news_m,
    )
    panel = open_vote_panel(tmp_path)
    assert panel.n_days == 6 and panel.n_assets == 3
    # Strict PIT lookup
    assert panel.day_index(t0 - timedelta(hours=1)) == -1
    assert panel.day_index(t0) == 0
    assert panel.day_index(dates[2] + timedelta(hours=12)) == 2

    # Window left-padding on early day
    w = panel.slice_window(panel.raw_market, day_idx=1, window=5)
    assert w.shape == (5, 4)
    assert np.isnan(w[:3]).all()
    np.testing.assert_allclose(w[3:], raw_m[:2])


def test_evaluate_oof_votes_metrics() -> None:
    probs = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.1, 0.2, 0.7],
            [np.nan, np.nan, np.nan],  # untested row ignored
        ]
    )
    y = np.array([-1, 0, 1, -1, 1, 0])
    mkts = ["equity", "equity", "equity", "crypto", "crypto", "crypto"]
    m = evaluate_oof_votes(probs, y, mkts)
    assert m["overall"]["n"] == 5
    assert m["overall"]["accuracy"] == 1.0
    assert m["overall"]["log_loss"] < m["overall"]["prior_log_loss"]
    assert m["equity"]["rank_ic"] > 0.9


@pytest.mark.db
def test_per_slot_vote_dispatch_and_oof_writer(db_conn: psycopg.Connection) -> None:
    settings = load()
    asof = datetime(2026, 12, 4, 23, 0, tzinfo=UTC)
    run_id = "20261204T2330Z-test_vote-0001"
    db_conn.execute(
        "INSERT INTO runs (run_id, stage, profile, status, config_hash, git_sha) "
        "VALUES (%s, 'rules_daily', 'paper', 'running', 'h', '0000000')",
        (run_id,),
    )
    slots.ensure_stubs(db_conn)
    registry.register(db_conn, "mlp_v1", 1, "mlp", {"test": True}, {})
    registry.activate(db_conn, "mlp", "mlp_v1", 1, "test active mlp")

    # Write OOF rows for mlp_v1
    n_oof = write_oof_votes(
        db_conn,
        "mlp_v1",
        1,
        [(1, asof, "equity", 0.2, 0.3, 0.5), (1, asof, "crypto", 0.1, 0.2, 0.7)],
    )
    assert n_oof == 2

    # Register a fake runner for mlp only; other 4 vote slots remain on stubs
    called: list[tuple[str, int]] = []

    def _fake_mlp(conn, cfg, model, ver, rid, ts) -> int:
        called.append((model, ver))
        return write_live_votes(
            conn, rid, ts, model, ver, {"equity": (0.2, 0.2, 0.6), "crypto": (0.3, 0.3, 0.4)}
        )

    clear_vote_runners()
    register_vote_runner("mlp", _fake_mlp)
    try:
        baseline = pd.DataFrame(
            {"s": [0.5], "c": [0.6]}, index=pd.Index([1], name="asset_id")
        )
        # Need asset 1 for meta_scores FK if enforced; check with empty baseline if no asset 1
        out = slots.run_chain(db_conn, settings, run_id, asof, baseline.iloc[:0])
        assert out.empty
        assert called == [("mlp_v1", 1)]

        rows = db_conn.execute(
            "SELECT model, market FROM model_votes WHERE kind = 'live' AND run_id = %s "
            "ORDER BY model, market",
            (run_id,),
        ).fetchall()
        models_written = {r[0] for r in rows}
        assert "mlp_v1" in models_written
        assert "stub_cnn1" in models_written
        assert "stub_polymarket" in models_written
        assert len(rows) == 10  # 5 vote slots x 2 markets
    finally:
        clear_vote_runners()
