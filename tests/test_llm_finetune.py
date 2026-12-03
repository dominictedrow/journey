"""Tests for Phase 8 step 5: LLM fine-tuning data targets, PIT split, and fine-tune loop."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from qt.common import config
from qt.common.config import LlmFinetuneCfg, ResourcesCfg
from qt.models.llm.data import (
    FineTuneSample,
    compute_delta_targets,
    event_class,
    filter_closed,
    fit_feature_std,
    sentiment_bin,
    walk_forward_split_articles,
)
from qt.models.llm.heads import HeadsSpec
from qt.models.llm.numeric import NumericSpec
from qt.models.llm.passes import NewsLlmSpec
from qt.models.llm.train import finetune_llm
from qt.models.llm.trunk import DecoderTrunk, TrunkSpec


def _tiny_spec(*, context: str = "hybrid") -> NewsLlmSpec:
    d = 32
    return NewsLlmSpec(
        trunk=TrunkSpec(vocab_size=128, layers=2, heads=4, d=d, checkpointing=True),
        numeric=NumericSpec(
            n_assets=4, n_asset_features=3, n_market_features=2, d=d, context=context  # type: ignore[arg-type]
        ),
        heads=HeadsSpec(
            d=d,
            n_assets=4,
            n_asset_features=3,
            n_keywords=6,
            sentiment_bins=21,
            n_events=11,
            delta_clip=1.0,
            huber_delta=0.1,
        ),
    )


def _ft_cfg(ckpt_dir: Path, *, epochs: int = 2) -> LlmFinetuneCfg:
    return LlmFinetuneCfg(
        ckpt_dir=str(ckpt_dir),
        max_text_tokens=32,
        epochs=epochs,
        micro_batch=2,
        grad_accum=2,
        lr=1e-3,
        min_lr=1e-4,
        warmup_frac=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        val_frac=0.25,
        embargo_days=2,
        lang_loss_weight=1.0,
        delta_loss_weight=1.0,
        seed=7,
    )


def _res_cfg() -> ResourcesCfg:
    return ResourcesCfg(
        ram_cap_gb=4.0,
        train_blackout_et=["18:00", "19:45"],
        num_workers=0,
        pin_memory_mb=64,
    )


def _make_samples(n: int = 8) -> list[FineTuneSample]:
    rng = np.random.default_rng(123)
    base = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    out: list[FineTuneSample] = []
    for i in range(n):
        rel = base + timedelta(days=i * 3)
        known = rel + timedelta(days=1)
        ment = np.zeros(4, dtype=bool)
        ment[i % 4] = True
        out.append(
            FineTuneSample(
                article_id=100 + i,
                released_at=rel,
                known_at=known,
                text_ids=[1] + rng.integers(6, 120, size=6 + (i % 4)).tolist() + [5],
                mentioned_mask=ment,
                asset_values=rng.normal(size=(4, 3)).astype(np.float32),
                market_values=rng.normal(size=(2,)).astype(np.float32),
                tickers_target=ment.astype(np.float32),
                keywords_target=(rng.random(6) > 0.7).astype(np.float32),
                sentiment_target=int(i % 21),
                event_target=int(i % 11),
                asset_delta_target=np.clip(rng.normal(size=(4, 3)), -1, 1).astype(np.float32),
                market_delta_target=np.clip(rng.normal(size=(2,)), -1, 1).astype(np.float32),
            )
        )
    return out


def test_weak_labels_sentiment_and_event() -> None:
    cfg = config.load().config.models.llm
    assert sentiment_bin(-2.5, 1.0, 21) == 0
    assert sentiment_bin(0.0, 1.0, 21) == 10
    assert sentiment_bin(3.0, 1.0, 21) == 20
    assert sentiment_bin(float("nan"), 1.0, 21) == 10

    # 8-K item codes map per config; unmapped falls back to other
    assert cfg.events[event_class("edgar_8k", "anything", ["2.02"], cfg)] == "earnings"
    assert cfg.events[event_class("edgar_8k", "anything", ["1.01"], cfg)] == "m_and_a"
    assert cfg.events[event_class("edgar_8k", "anything", ["9.99"], cfg)] == "other"

    # RSS keyword map (case-insensitive) + other fallback
    ev_fed = event_class("cnbc_markets", "FOMC signals rate cut", None, cfg)
    assert cfg.events[ev_fed] == "macro_fed"
    assert cfg.events[event_class("cnbc_markets", "Quiet trading day", None, cfg)] == "other"


def test_delta_targets_and_pit_walk_forward_split() -> None:
    train_panels = np.array([[[1.0, 5.0], [3.0, 5.0]], [[5.0, 5.0], [7.0, 5.0]]], dtype=np.float32)
    std = fit_feature_std(train_panels)
    assert np.isfinite(std[0]) and std[0] > 0
    assert np.isnan(std[1])  # constant feature -> NaN std -> masked out

    p0 = np.array([[1.0, 5.0], [2.0, float("nan")]], dtype=np.float32)
    p1 = np.array([[20.0, 6.0], [0.0, 5.0]], dtype=np.float32)
    delta = compute_delta_targets(p0, p1, std, clip=1.0)
    assert delta[0, 0] == pytest.approx(1.0)  # clipped to +1.0
    assert np.isnan(delta[0, 1])              # constant feature stays NaN
    assert np.isnan(delta[1, 1])              # missing input stays NaN

    # Chronological split with embargo
    base = datetime(2025, 1, 1, tzinfo=UTC)
    dates = [base + timedelta(days=i) for i in range(20)]
    tr, va = walk_forward_split_articles(dates, val_frac=0.2, embargo_days=3)
    assert max(dates[i] for i in tr) <= min(dates[i] for i in va) - timedelta(days=3)
    assert set(tr).isdisjoint(va)

    # Closed-label filter drops open/future samples
    samples = _make_samples(6)
    asof = samples[3].known_at
    closed = filter_closed(samples, asof)
    assert len(closed) == 4
    assert all(s.known_at <= asof for s in closed)


def test_finetune_loads_pretrain_ckpt_logs_per_head_metrics_and_resumes(tmp_path: Path) -> None:
    spec = _tiny_spec(context="hybrid")
    # Write a matching pretrained trunk checkpoint to verify trunk weight loading.
    pt_path = tmp_path / "pretrain_latest.pt"
    trunk = DecoderTrunk(spec.trunk)
    torch.save({"model": trunk.state_dict(), "step": 10}, pt_path)

    samples = _make_samples(8)
    train_s, val_s = samples[:6], samples[6:]
    ckpt_dir = tmp_path / "ft_ckpt"

    r1 = finetune_llm(
        spec,
        _ft_cfg(ckpt_dir, epochs=1),
        _res_cfg(),
        train_s,
        val_s,
        ckpt_dir=ckpt_dir,
        pretrain_ckpt=pt_path,
        gpu=None,
        resume=True,
        check_resources=False,
    )
    assert r1.status == "completed"
    assert r1.epoch == 1
    assert r1.ckpt_path.exists()
    assert r1.best_ckpt_path.exists()
    for key in (
        "tickers_bce",
        "keywords_bce",
        "sentiment_ce",
        "sentiment_acc",
        "event_ce",
        "event_acc",
        "delta_huber",
        "total_loss",
    ):
        assert key in r1.val_metrics and np.isfinite(r1.val_metrics[key])

    # Resume to epoch 2
    r2 = finetune_llm(
        spec,
        _ft_cfg(ckpt_dir, epochs=2),
        _res_cfg(),
        train_s,
        val_s,
        ckpt_dir=ckpt_dir,
        pretrain_ckpt=None,
        gpu=None,
        resume=True,
        check_resources=False,
    )
    assert r2.status == "completed"
    assert r2.epoch == 2
    hist = [json.loads(ln) for ln in r2.history_path.read_text(encoding="utf-8").splitlines()]
    assert [h["epoch"] for h in hist] == [1, 2]


def test_finetune_live_hybrid_fallback_and_blackout_pause(tmp_path: Path) -> None:
    spec = _tiny_spec(context="full")
    samples = _make_samples(6)
    train_s, val_s = samples[:4], samples[4:]

    # 1. Projected hours cap triggers full -> hybrid fallback cleanly
    res = finetune_llm(
        spec,
        _ft_cfg(tmp_path / "fb", epochs=1),
        _res_cfg(),
        train_s,
        val_s,
        ckpt_dir=tmp_path / "fb",
        max_finetune_hours=1e-9,
        gpu=None,
        resume=False,
        check_resources=False,
    )
    assert res.status == "completed"
    assert res.fallback_to_hybrid is True
    assert res.active_context == "hybrid"
    assert res.fallback_reason and "projected_" in res.fallback_reason

    # 2. Blackout pause mid-run
    safe = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
    blackout = datetime(2026, 12, 3, 23, 30, tzinfo=UTC)  # 18:30 ET
    times = iter([safe, blackout])
    paused = finetune_llm(
        _tiny_spec(context="hybrid"),
        _ft_cfg(tmp_path / "bo", epochs=2),
        _res_cfg(),
        train_s,
        val_s,
        ckpt_dir=tmp_path / "bo",
        gpu=None,
        resume=False,
        check_resources=True,
        now_fn=lambda: next(times, blackout),
        free_ram=16 * 1024**3,
    )
    assert paused.status == "paused_blackout"
    assert paused.epoch == 0
    assert paused.ckpt_path.exists()


@pytest.mark.gpu
def test_finetune_tiny_on_cuda(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    spec = _tiny_spec(context="hybrid")
    samples = _make_samples(6)
    res = finetune_llm(
        spec,
        _ft_cfg(tmp_path / "cuda_ft", epochs=1),
        _res_cfg(),
        samples[:4],
        samples[4:],
        ckpt_dir=tmp_path / "cuda_ft",
        gpu=0,
        resume=False,
        check_resources=False,
    )
    assert res.status == "completed"
    assert np.isfinite(res.best_val_loss)
