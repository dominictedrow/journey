"""Tests for Stoikov/TBL labels, Purged+Embargoed OOF engine, and Specialists #1, #2, #3."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.device import default_dtype, select_device
from dt.common.schemas import SPECIALIST_ORDER, BookSnapshotContract, SpecialistOutput
from dt.labels.stoikov_tbl import (
    compute_concurrency_uniqueness,
    compute_spread_clearing_labels,
    compute_stoikov_microprice_series,
    compute_triple_barrier_labels,
    ewma_volatility_1m,
)
from dt.models.deltalag import DeltaLagModel
from dt.models.mbo_fusion import MBOFusionModel
from dt.models.oof import (
    PurgedWalkForwardSplitter,
    load_oof_parquet,
    run_oof_trainer,
    save_oof_parquet,
)
from dt.models.tlob import TLOBModel


def test_stoikov_microprice_and_ewma_vol_causality() -> None:
    # Heavy bid size should pull micro-price closer to ask
    bp = np.array([[6000.0, 5999.75, 5999.5]])
    ap = np.array([[6000.25, 6000.5, 6000.75]])
    bs = np.array([[100.0, 80.0, 60.0]])
    az = np.array([[10.0, 10.0, 10.0]])
    micro = compute_stoikov_microprice_series(bp, bs, ap, az, levels=3)
    assert 6000.125 < micro[0] < 6000.25

    rng = np.random.default_rng(5)
    px = 6000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=80)))
    px_pert = px.copy()
    px_pert[51:] *= 1.5
    v1 = ewma_volatility_1m(px)
    v2 = ewma_volatility_1m(px_pert)
    np.testing.assert_allclose(v1[:51], v2[:51], atol=1e-9)


def test_triple_barrier_labels_1555_and_early_close_1255_caps() -> None:
    cal = IntradaySessionCalendar()

    # Normal session: 2026-03-10 from 15:30 ET to 16:00 ET (31 bars)
    start_et = datetime(2026, 3, 10, 15, 30, tzinfo=ET)
    ts_norm = [(start_et + timedelta(minutes=i)).astimezone(UTC) for i in range(31)]
    # Flat prices until 15:56 ET where a giant jump happens -> MUST NOT be seen by 15:48 ET bar!
    px_norm = np.full(31, 6000.0, dtype=np.float64)
    px_norm[26:] = 6100.0  # 15:56 ET onwards

    tbl = compute_triple_barrier_labels(px_norm, ts_norm, horizon_min=15, calendar=cal)
    flat_utc = cal.flat_by_utc(date(2026, 3, 10))  # 15:55 ET
    # Every bar starting <= 15:55 ET must have t1_utc <= 15:55 ET
    pre_flat = tbl[tbl["t0_utc"] <= flat_utc]
    assert (pre_flat["t1_utc"] <= flat_utc).all()
    # Bar at 15:48 ET (idx 18) has 15m horizon -> capped at 15:55 ET -> misses 15:56 jump -> label 0
    assert int(tbl.iloc[18]["label"]) == 0
    assert tbl.iloc[18]["t1_utc"].to_pydatetime() == flat_utc
    # Bar at 15:55 ET (idx 25) gets flat_cutoff
    assert tbl.iloc[25]["barrier_hit"] == "flat_cutoff"
    # Minimum barrier tick floor enforced (3 * 0.25 / 6000.0 = 0.000125)
    assert (tbl["pt_ret"] >= 3 * 0.25 / 6000.0 - 1e-12).all()
    assert (tbl["sl_ret"] >= 3 * 0.25 / 6000.0 - 1e-12).all()

    # Early close session: 2025-11-28 (Black Friday, 13:00 ET close, 12:55 ET flat)
    ec_start = datetime(2025, 11, 28, 12, 35, tzinfo=ET)
    ts_ec = [(ec_start + timedelta(minutes=i)).astimezone(UTC) for i in range(26)]
    px_ec = np.full(26, 6000.0, dtype=np.float64)
    px_ec[21:] = 5900.0  # 12:56 ET crash AFTER 12:55 ET flat cutoff
    tbl_ec = compute_triple_barrier_labels(px_ec, ts_ec, horizon_min=15, calendar=cal)
    ec_flat = cal.flat_by_utc(date(2025, 11, 28))
    assert ec_flat.astimezone(ET).hour == 12 and ec_flat.astimezone(ET).minute == 55
    assert int(tbl_ec.iloc[13]["label"]) == 0  # 12:48 ET capped at 12:55 ET
    assert tbl_ec.iloc[13]["t1_utc"].to_pydatetime() == ec_flat


def test_concurrency_uniqueness_and_spread_clearing_labels() -> None:
    # Non-overlapping intervals -> uniqueness == 1.0
    u_disjoint = compute_concurrency_uniqueness(
        np.array([0, 5, 10]), np.array([4, 9, 14]), n_bars=15
    )
    np.testing.assert_allclose(u_disjoint, np.ones(3), atol=1e-9)

    # Identical overlapping intervals -> uniqueness == 0.5
    u_overlap = compute_concurrency_uniqueness(np.array([0, 0]), np.array([5, 5]), n_bars=10)
    np.testing.assert_allclose(u_overlap, np.array([0.5, 0.5]), atol=1e-9)

    # Spread-clearing labels
    mids = np.concatenate([np.full(10, 6000.0), np.full(10, 6002.0), np.full(10, 5998.0)])
    spreads = np.full(30, 0.25)
    sc = compute_spread_clearing_labels(mids, spreads, smooth_window=3, horizon_bars=5)
    assert sc[9] == 2   # Up_Clear ahead of jump to 6002
    assert sc[19] == 0  # Down_Clear ahead of drop to 5998
    assert sc[3] == 1   # Trapped_In_Spread during flat region


def test_purged_embargoed_oof_splitter_and_parquet_roundtrip(tmp_path: Path) -> None:
    # 10 sessions x 40 bars = 400 samples, each with 15-minute label horizon
    t0_list: list[datetime] = []
    t1_list: list[datetime] = []
    base_day = datetime(2026, 3, 2, 14, 31, tzinfo=UTC)
    for d in range(10):
        day0 = base_day + timedelta(days=d)
        for m in range(40):
            t0 = day0 + timedelta(minutes=m)
            t0_list.append(t0)
            t1_list.append(t0 + timedelta(minutes=15))

    # 1) Walk-forward mode: verify zero overlap & strict purge gap
    wf = PurgedWalkForwardSplitter(
        n_splits=4, purge_minutes=30, embargo_minutes=60, min_train_sessions=3, mode="walk_forward"
    )
    folds = wf.split(t0_list, t1_list)
    assert len(folds) == 4
    purge_td = timedelta(minutes=30)
    for f in folds:
        max_train_t1 = max(t1_list[int(i)] for i in f.train_indices)
        min_test_t0 = min(t0_list[int(j)] for j in f.test_indices)
        assert max_train_t1 < min_test_t0
        assert max_train_t1 <= min_test_t0 - purge_td
        assert set(f.train_indices.tolist()).isdisjoint(set(f.test_indices.tolist()))

    # 2) Purged k-fold mode on a single continuous session: verify BOTH purge and embargo!
    t0_cont = [base_day + timedelta(minutes=m) for m in range(300)]
    t1_cont = [t + timedelta(minutes=15) for t in t0_cont]
    pkf = PurgedWalkForwardSplitter(
        n_splits=5, purge_minutes=20, embargo_minutes=30, mode="purged_kfold"
    )
    kfolds = pkf.split(t0_cont, t1_cont)
    assert len(kfolds) == 5
    for f in kfolds:
        test_start = min(t0_cont[int(j)] for j in f.test_indices)
        test_end = max(t1_cont[int(j)] for j in f.test_indices)
        for idx in f.train_indices:
            ti0 = t0_cont[int(idx)]
            ti1 = t1_cont[int(idx)]
            if ti0 < test_start:
                assert ti1 <= test_start - timedelta(minutes=20)
            else:
                assert ti0 >= test_end + timedelta(minutes=30)
    # Middle folds must have both purged and embargoed counts > 0
    assert kfolds[2].purged_count > 0
    assert kfolds[2].embargoed_count > 0

    # 3) OOF trainer + Parquet round-trip
    def fake_fit_predict(fold) -> list[SpecialistOutput]:
        return [
            SpecialistOutput(
                specialist_name="mbo_fusion",
                decision_ts_utc=t0_list[int(idx)],
                scalars={"net_dir": 0.1 * fold.fold_id},
                scalar_vec=np.array([0.2, 0.5, 0.3], dtype=np.float32),
                latent=np.full(32, float(fold.fold_id), dtype=np.float32),
                is_oof=True,
            )
            for idx in fold.test_indices[:5]
        ]

    outs, fids = run_oof_trainer("mbo_fusion", t0_list, t1_list, fake_fit_predict, splitter=wf)
    assert len(outs) == 20
    pq_path = save_oof_parquet(outs, fids, tmp_path / "mbo_oof.parquet")
    loaded_outs, loaded_fids = load_oof_parquet(pq_path)
    assert loaded_fids == fids
    assert len(loaded_outs) == len(outs)
    assert loaded_outs[0].specialist_name == "mbo_fusion"
    assert loaded_outs[0].is_oof is True
    np.testing.assert_allclose(loaded_outs[-1].latent, outs[-1].latent)


def _dummy_book(ts: datetime) -> BookSnapshotContract:
    rng = np.random.default_rng(123)
    return BookSnapshotContract(
        tier="databento_l3",
        as_of_utc=ts,
        mid_price=6000.0,
        micro_price=6000.05,
        spread_ticks=1.0,
        event_types=rng.integers(0, 8, size=(128,), dtype=np.int64),
        event_cont=rng.normal(0.0, 1.0, size=(128, 5)).astype(np.float32),
        slow_stats=rng.normal(0.0, 1.0, size=(12,)).astype(np.float32),
        lob_seq=rng.normal(0.0, 1.0, size=(128, 40)).astype(np.float32),
        bid_walls=rng.normal(0.0, 1.0, size=(5, 8)).astype(np.float32),
        ask_walls=rng.normal(0.0, 1.0, size=(5, 8)).astype(np.float32),
    )


def test_specialist_1_mbo_fusion_forward_backward_and_predict_output() -> None:
    device = select_device()
    dtype = default_dtype(device)
    model = MBOFusionModel().to(device=device, dtype=dtype)

    n_params = model.param_count()
    assert 10_000 <= n_params <= 30_000

    B, L = 4, 128
    ev_t = torch.randint(0, 8, (B, L), device=device)
    ev_c = torch.randn((B, L, 5), device=device, dtype=dtype)
    slow = torch.randn((B, 12), device=device, dtype=dtype)

    out = model(ev_t, ev_c, slow)
    assert out["dir_logits"].shape == (B, 3)
    assert out["dir_probs"].shape == (B, 3)
    assert out["sweep_prob"].shape == (B,)
    assert out["latent"].shape == (B, 32)
    np.testing.assert_allclose(
        out["dir_probs"].detach().cpu().sum(dim=-1).numpy(), np.ones(B), atol=1e-5
    )

    loss = out["dir_logits"].pow(2).mean() + out["sweep_logit"].pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    book = _dummy_book(datetime(2026, 3, 10, 14, 35, tzinfo=UTC))
    spec = model.predict_output(book, is_oof=True)
    assert spec.specialist_name == "mbo_fusion"
    assert spec.specialist_name in SPECIALIST_ORDER
    assert spec.latent.shape == (32,)
    assert spec.is_oof is True
    prob_sum = sum(spec.scalars[k] for k in ("p_down", "p_flat", "p_up"))
    assert prob_sum == pytest.approx(1.0, abs=1e-5)


def test_specialist_2_tlob_forward_backward_and_predict_output() -> None:
    device = select_device()
    dtype = default_dtype(device)
    model = TLOBModel().to(device=device, dtype=dtype)

    B, T, F_dim = 3, 128, 40
    lob = torch.randn((B, T, F_dim), device=device, dtype=dtype)
    out = model(lob)

    assert out["spread_clear_logits"].shape == (B, 3)
    assert out["spread_clear_probs"].shape == (B, 3)
    assert out["clear_prob"].shape == (B,)
    assert out["latent"].shape == (B, 64)
    np.testing.assert_allclose(
        out["spread_clear_probs"].detach().cpu().sum(dim=-1).numpy(), np.ones(B), atol=1e-5
    )

    loss = out["spread_clear_logits"].pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    book = _dummy_book(datetime(2026, 3, 10, 14, 35, tzinfo=UTC))
    spec = model.predict_output(book, is_oof=True)
    assert spec.specialist_name == "tlob"
    assert spec.specialist_name in SPECIALIST_ORDER
    assert spec.latent.shape == (64,)
    assert 0.0 <= spec.scalars["clear_prob"] <= 1.0


def test_specialist_3_deltalag_forward_backward_topk_pruning_and_predict_output() -> None:
    device = select_device()
    dtype = default_dtype(device)
    model = DeltaLagModel().to(device=device, dtype=dtype)

    B, N, T, F_dim = 2, 32, 24, 10
    panel = torch.randn((B, N, T, F_dim), device=device, dtype=dtype)
    cap_w = torch.softmax(torch.linspace(3.0, 0.0, N, device=device, dtype=dtype), dim=0)
    cap_w = cap_w.unsqueeze(0).expand(B, -1)
    priors = torch.randn((B, N, 3), device=device, dtype=dtype)

    out = model(panel, cap_weights=cap_w, pm_priors=priors)
    assert out["stock_scores"].shape == (B, N)
    assert out["index_ripple"].shape == (B,)
    assert out["leader_lagger_spread"].shape == (B,)
    assert out["sparse_leader_graph"].shape == (B, N, 10, 3)
    assert out["latent"].shape == (B, 32)

    # Verify Top-K hard pruning invariants: no self-loops, valid lags 1..8, weights sum to 1
    graph = out["sparse_leader_graph"].detach().cpu().numpy()
    for b in range(B):
        for i in range(N):
            leaders = graph[b, i, :, 0]
            lags = graph[b, i, :, 1]
            weights = graph[b, i, :, 2]
            assert not np.any(leaders == i)
            assert np.all((lags >= 1.0) & (lags <= 8.0))
            assert np.sum(weights) == pytest.approx(1.0, abs=1e-5)

    loss = out["index_ripple"].pow(2).mean() + out["stock_scores"].pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    spec = model.predict_output(
        panel[0].detach().cpu().numpy(),
        datetime(2026, 3, 10, 14, 35, tzinfo=UTC),
        cap_weights=cap_w[0].detach().cpu().numpy(),
        pm_priors=priors[0].detach().cpu().numpy(),
        is_oof=True,
    )
    assert spec.specialist_name == "deltalag"
    assert spec.specialist_name in SPECIALIST_ORDER
    assert spec.latent.shape == (32,)
    assert "index_ripple" in spec.scalars
    assert "leader_lagger_spread" in spec.scalars
