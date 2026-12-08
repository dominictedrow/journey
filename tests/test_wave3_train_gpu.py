"""Wave 3 tests: PIT holdout guards, numerical safety, and RTX 5070 GPU/VRAM optimizations."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from qt.common.config import HoldoutCfg, TokenizerCfg
from qt.models.train import calibrate, device, memmap, streaming, trainer
from qt.models.train.scaler import Scaler
from qt.models.train.split import inner_split
from qt.validation.holdout import HoldoutError

HOLD = HoldoutCfg(start=date(2025, 12, 1))
CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------- 1. Sealed holdout guard
def test_inner_split_refuses_known_on_or_after_holdout() -> None:
    # Decision dates are < 2025-12-01, but the last row's label becomes known on 2025-12-01.
    decision = np.array(
        ["2025-11-24", "2025-11-25", "2025-11-26", "2025-11-27", "2025-11-28"],
        dtype="datetime64[D]",
    )
    known = np.array(
        ["2025-11-25", "2025-11-26", "2025-11-27", "2025-11-28", "2025-12-01"],
        dtype="datetime64[D]",
    )
    with pytest.raises(HoldoutError):
        inner_split(decision, known, np.arange(len(decision)), 0.2, 0.0, HOLD)

    # When both decision and known are strictly before 2025-12-01, split succeeds.
    known_safe = np.array(
        ["2025-11-25", "2025-11-26", "2025-11-27", "2025-11-28", "2025-11-29"],
        dtype="datetime64[D]",
    )
    inn = inner_split(decision, known_safe, np.arange(len(decision)), 0.2, 0.0, HOLD)
    assert len(inn.fit) > 0 and len(inn.val) > 0


def test_svm_fit_drops_rows_with_known_in_holdout(settings, monkeypatch, tmp_path: Path) -> None:
    from qt.models import registry
    from qt.models.svm import job, vocab

    n = 60
    rel = pd.date_range("2025-01-01 15:00", periods=n, freq="D", tz="UTC")
    pos = np.arange(n) % 2 == 0
    df = pd.DataFrame(
        {
            "article_id": np.arange(n),
            "source": np.where(pos, "edgar_8k", "cnbc_markets"),
            "released_at": rel,
            "tickers": [["AAA"]] * n,
            "text": np.where(pos, "company cuts guidance sharply", "routine board meeting notice"),
            "label": pos.astype(int),
            "known_at": rel + pd.Timedelta(hours=7),
        }
    )
    # Released before holdout (Nov 28), but label becomes known ON holdout.start (Dec 1).
    leaker = df.iloc[[0]].assign(
        article_id=999,
        released_at=pd.Timestamp("2025-11-28 21:00", tz="UTC"),
        known_at=pd.Timestamp("2025-12-01 21:30", tz="UTC"),
        text="leakedknownholdouttoken",
    )

    class _FakeCursor:
        def fetchone(self):
            return (0,)

    class _FakeConn:
        def execute(self, *_a, **_k):
            return _FakeCursor()

        def commit(self):
            pass

    monkeypatch.setattr(job, "labeled", lambda c, s, a: pd.concat([df, leaker], ignore_index=True))
    cpu_plan = device.DevicePlan("cpu", None, False, False)
    monkeypatch.setattr(device, "detect", lambda gpu, mode: cpu_plan)

    saved_dir = tmp_path / "svm_v1"
    monkeypatch.setattr(
        registry,
        "register",
        lambda conn, name, version, slot, conf, pins, metrics, root=None: saved_dir,
    )

    name, ver = job.fit(_FakeConn(), settings, datetime(2026, 1, 15, tzinfo=UTC), root=tmp_path)
    assert name == job.NAME and ver == 1
    terms = vocab.Vocab.load(saved_dir).terms
    assert not any("leakedknownholdouttoken" in t for t in terms)


def test_llm_job_filters_known_in_holdout(settings, monkeypatch, tmp_path: Path) -> None:
    from qt.models import tokenizer as qt_tok
    from qt.models.llm import job as llm_job
    from qt.models.svm.vocab import Vocab

    tok_dir = tmp_path / "corpus"
    tok_dir.mkdir()
    tok = qt_tok.train(
        ["company reports strong earnings beat guidance"] * 10,
        TokenizerCfg(
            vocab=64,
            min_frequency=1,
            special=["<pad>", "<bos>", "<eos>", "<num>", "<mask>", "<sep>"],
        ),
    )
    tok.save(str(tok_dir / "tokenizer.json"))

    cfg_llm = settings.config.models.llm.model_copy(
        update={
            "pretrain": settings.config.models.llm.pretrain.model_copy(
                update={"corpus_dir": str(tok_dir), "ckpt_dir": str(tmp_path / "pt")}
            ),
            "finetune": settings.config.models.llm.finetune.model_copy(
                update={"ckpt_dir": str(tmp_path / "ft"), "epochs": 1, "embargo_days": 0}
            ),
        }
    )
    s2 = replace(
        settings,
        config=settings.config.model_copy(
            update={"models": settings.config.models.model_copy(update={"llm": cfg_llm})}
        ),
    )

    # 3 articles: two safely pre-holdout, one released Nov 28 with known_at Dec 1 (in holdout).
    arts = pd.DataFrame(
        {
            "article_id": [1, 2, 3],
            "source": ["cnbc_markets", "cnbc_markets", "cnbc_markets"],
            "released_at": [
                pd.Timestamp("2025-11-20 15:00", tz="UTC"),
                pd.Timestamp("2025-11-24 15:00", tz="UTC"),
                pd.Timestamp("2025-11-28 21:00", tz="UTC"),
            ],
            "tickers": [["AAA"], ["AAA"], ["AAA"]],
            "text": ["earnings beat", "guidance raised", "leaked holdout article"],
        }
    )
    sent_map = {
        1: (12, datetime(2025, 11, 21, 21, 0, tzinfo=UTC)),
        2: (14, datetime(2025, 11, 25, 21, 0, tzinfo=UTC)),
        3: (18, datetime(2025, 12, 1, 21, 0, tzinfo=UTC)),  # known_at on holdout.start -> dropped
    }
    panel_days = [date(2025, 11, 20), date(2025, 11, 24), date(2025, 11, 25), date(2025, 11, 28)]
    a_panels = {d: np.ones((1, 2), dtype=np.float32) for d in panel_days}
    m_panels = {d: np.ones((1,), dtype=np.float32) for d in panel_days}

    voc = Vocab(["earnings"], np.array([1.0]), (1, 1))
    monkeypatch.setattr(llm_job, "_active_svm_vocab", lambda conn, root: voc)
    monkeypatch.setattr("qt.models.svm.job.load_articles", lambda conn, st, asof: arts)
    monkeypatch.setattr(
        "qt.labels.build.adjusted_series",
        lambda conn, st, asof, tickers: (pd.DataFrame(), {}, lambda *a: None),
    )
    monkeypatch.setattr(
        llm_job, "_article_sentiment_and_known", lambda a, r, asof, n_bins: sent_map
    )
    monkeypatch.setattr(
        llm_job,
        "_load_or_build_panel_cache",
        lambda conn, st, d0, d1, cdir: (
            [1],
            ["AAA"],
            [("f1", 1), ("f2", 1)],
            [("m1", 1)],
            a_panels,
            m_panels,
        ),
    )

    seen_ids: list[int] = []

    def _fake_finetune(spec, ft_cfg, res_cfg, train_ds, val_ds, **kw):
        for ds in (train_ds, val_ds):
            for i in range(len(ds)):
                seen_ids.append(ds[i].article_id)
        raise RuntimeError("stop_after_dataset_check")

    monkeypatch.setattr("qt.models.llm.train.finetune_llm", _fake_finetune)

    with pytest.raises(RuntimeError, match="stop_after_dataset_check"):
        llm_job.fit(None, s2, datetime(2026, 1, 15, tzinfo=UTC), root=tmp_path)

    assert 3 not in seen_ids
    assert set(seen_ids) == {1, 2}


# ---------------------------------------------------------------- 2. Numerical safety
def test_memmap_export_clips_float16_overflow_and_sanitizes_inf(tmp_path: Path) -> None:
    f16_max = float(np.finfo(np.float16).max)
    x = np.array(
        [
            [1e6, -1e6, 1e300],
            [-1e300, np.inf, -np.inf],
            [np.nan, 42.5, -12.25],
        ],
        dtype=np.float64,
    )
    p = memmap.export(x, tmp_path, "safe_f16")
    m = memmap.open_ro(p)
    assert m.dtype == np.float16
    assert not np.isinf(m).any()
    assert float(m[0, 0]) == f16_max
    assert float(m[0, 1]) == -f16_max
    assert float(m[0, 2]) == f16_max
    assert float(m[1, 0]) == -f16_max
    assert float(m[1, 1]) == f16_max
    assert float(m[1, 2]) == -f16_max
    assert np.isnan(m[2, 0])
    assert float(m[2, 1]) == pytest.approx(42.5)
    assert float(m[2, 2]) == pytest.approx(-12.25)


def test_scaler_handles_infinities_in_fit_and_transform() -> None:
    x_fit = np.array(
        [
            [1.0, np.inf, -np.inf],
            [3.0, -np.inf, np.nan],
            [np.inf, 2.0, np.inf],
        ],
        dtype=np.float64,
    )
    s = Scaler.fit(x_fit)
    assert np.isfinite(s.mean).all() and np.isfinite(s.std).all()
    assert s.mean[0] == pytest.approx(2.0)
    assert s.std[0] == pytest.approx(1.0)
    assert s.mean[2] == pytest.approx(0.0) and s.std[2] == pytest.approx(1.0)

    x_in = np.array([[np.inf, -np.inf, np.nan], [1e40, -1e40, 2.0]], dtype=np.float64)
    z = s.transform(x_in)
    assert z.dtype == np.float32
    assert np.isfinite(z).all()
    assert z[0].tolist() == [0.0, 0.0, 0.0]
    assert z[1, 0] == 0.0 and z[1, 1] == 0.0


def test_fit_temperature_clamps_extremes_and_nan() -> None:
    # Perfectly separable logits would otherwise push T -> 0.
    sep_logits = np.array([[20.0, -20.0, -20.0], [-20.0, 20.0, -20.0], [-20.0, -20.0, 20.0]] * 20)
    sep_y = np.array([0, 1, 2] * 20)
    t_low = calibrate.fit_temperature(sep_logits, sep_y)
    assert np.isfinite(t_low)
    assert 1e-2 <= t_low <= 1e2

    # Completely inverted logits would otherwise push T -> +inf.
    inv_logits = -sep_logits
    t_high = calibrate.fit_temperature(inv_logits, sep_y)
    assert np.isfinite(t_high)
    assert 1e-2 <= t_high <= 1e2

    # NaN logits fall back cleanly inside [1e-2, 1e2].
    nan_logits = np.full((6, 3), np.nan)
    t_nan = calibrate.fit_temperature(nan_logits, np.array([0, 1, 2, 0, 1, 2]))
    assert np.isfinite(t_nan)
    assert 1e-2 <= t_nan <= 1e2


# ---------------------------------------------------------------- 3. GPU / VRAM / Streaming
class _ArrayDataset:
    def __init__(self, x: np.ndarray) -> None:
        self._x = x.astype(np.float32)

    def __len__(self) -> int:
        return len(self._x)

    def get_batch(self, indices: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(self._x[indices].copy())


def _tiny_vote_net(d: int = 4) -> nn.Module:
    return nn.Sequential(nn.Linear(d, 16), nn.GELU(), nn.Linear(16, 3))


def test_streaming_scaler_device_transform_and_compile_fallback(settings, monkeypatch) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(120, 4)).astype(np.float32) * 3.0 + 1.0
    y = np.where(x[:, 0] > 1.5, 1, np.where(x[:, 0] < 0.5, -1, 0))
    d = np.datetime64("2020-01-01") + np.arange(len(x)).astype("timedelta64[D]")
    inn = inner_split(d, d + np.timedelta64(1, "D"), np.arange(len(x)), 0.2, 0.1, HOLD)
    ds = _ArrayDataset(x)

    scaler = streaming.StreamingScaler.fit_batches(ds, inn.fit, batch_size=16)
    t_in = torch.tensor([[1.0, float("nan"), float("inf"), float("-inf")]], dtype=torch.float32)
    t_out = scaler.transform_tensor(t_in)
    assert t_out.device.type == "cpu" and torch.isfinite(t_out).all()

    # Compile fallback when torch.compile raises (e.g. missing Triton on Windows).
    def _fail_compile(_m):
        raise RuntimeError("no triton")

    monkeypatch.setattr(torch, "compile", _fail_compile)
    ms = settings.config.models.for_slot("mlp").model_copy(
        update={"max_epochs": 2, "batch_size": 16, "gpu": None}
    )
    plan_compile = device.DevicePlan("cpu", None, compile=True, fused_adamw=False)
    fit = streaming.train_streaming_one(_tiny_vote_net, ds, y, inn, ms, plan_compile, seed=0)
    assert fit.compiled is False
    probs = fit.predict_for(ds, inn.val, batch_size=16)
    assert probs.shape == (len(inn.val), 3) and np.allclose(probs.sum(axis=1), 1.0)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_tf32_streaming_gpu_scaler_and_trainer_cpu_offload(settings) -> None:
    plan = device.detect(0, "off")
    assert plan.device == "cuda:0"
    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.backends.cudnn.allow_tf32 is True
    assert torch.get_float32_matmul_precision() == "high"

    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 4)).astype(np.float32) * 4.0 + 2.0
    y = np.where(x[:, 0] > 2.5, 1, np.where(x[:, 0] < 1.5, -1, 0))
    d = np.datetime64("2020-01-01") + np.arange(len(x)).astype("timedelta64[D]")
    inn = inner_split(d, d + np.timedelta64(1, "D"), np.arange(len(x)), 0.2, 0.1, HOLD)

    # 1. StreamingScaler operates directly on cuda:0 and caches GPU stats
    ds = _ArrayDataset(x)
    sc = streaming.StreamingScaler.fit_batches(ds, inn.fit, batch_size=32)
    dev = torch.device("cuda:0")
    x_gpu = torch.from_numpy(x[:8]).to(dev)
    z_gpu = sc.transform_tensor(x_gpu)
    assert z_gpu.device == dev and torch.isfinite(z_gpu).all()
    assert dev in sc._dev_cache

    # 2. train_streaming_one runs on cuda:0, offloads model to CPU, logits_for uses bf16 cleanly
    ms = settings.config.models.for_slot("mlp").model_copy(
        update={"max_epochs": 3, "batch_size": 32, "seeds": 2}
    )
    sfit = streaming.train_streaming_one(_tiny_vote_net, ds, y, inn, ms, plan, seed=0)
    assert all(p.device.type == "cpu" for p in sfit.model.parameters())
    sp = sfit.predict_for(ds, inn.val, batch_size=32)
    assert sp.shape == (len(inn.val), 3) and np.allclose(sp.sum(axis=1), 1.0)
    assert all(p.device.type == "cpu" for p in sfit.model.parameters())

    # 3. trainer.train_seeds offloads finished seed models to CPU and predict_ensemble still works
    def _mlp(n_in: int, n_out: int, p: float) -> nn.Module:
        return nn.Sequential(nn.Linear(n_in, 16), nn.GELU(), nn.Dropout(p), nn.Linear(16, n_out))

    fits = trainer.train_seeds(_mlp, x, y, inn, ms, plan)
    assert len(fits) == 2
    for f in fits:
        assert all(p.device.type == "cpu" for p in f.model.parameters())
    ep = trainer.predict_ensemble(fits, x[inn.val])
    assert ep.shape == (len(inn.val), 3) and np.allclose(ep.sum(axis=1), 1.0)
    for f in fits:
        assert all(p.device.type == "cpu" for p in f.model.parameters())
