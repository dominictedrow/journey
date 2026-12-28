"""Phase 7 step 4: augmentation, memmap, resource guards, PP/EP parity, transform hook."""

import copy
import json
import sys
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from qt.common.config import HoldoutCfg  # noqa: E402
from qt.common.paths import REPO_ROOT  # noqa: E402
from qt.features import transforms  # noqa: E402
from qt.models.train import augment, device, memmap, parallel, resources, trainer  # noqa: E402
from qt.models.train.split import inner_split  # noqa: E402

TWO_GPUS = torch.cuda.is_available() and torch.cuda.device_count() >= 2


# ---------------------------------------------------------------- augmentation
def test_stationary_bootstrap_blocks():
    idx = augment.stationary_bootstrap(1000, 10, np.random.default_rng(0))
    assert idx.shape == (1000,) and idx.min() >= 0 and idx.max() < 1000
    runs = np.mean(np.diff(idx) % 1000 == 1)  # share of steps that continue a block
    assert 0.85 < runs < 0.95  # mean block 10 -> ~90% continuations
    assert len(augment.stationary_bootstrap(0, 10, np.random.default_rng(0))) == 0


def test_augmented_training_uses_fit_rows_only(settings, monkeypatch):
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=(n, 3))
    y = np.sign(np.round(x[:, 0])).astype(int)
    d = np.datetime64("2020-01-01") + np.arange(n).astype("timedelta64[D]")
    inner = inner_split(d, d + np.timedelta64(1, "D"), np.arange(n), 0.15, 0.1,
                        HoldoutCfg(start=date(2025, 12, 1)))  # fmt: skip
    seen = []
    real = augment.stationary_bootstrap

    def spy(k, mb, r):
        seen.append(k)
        return real(k, mb, r)

    monkeypatch.setattr(trainer, "stationary_bootstrap", spy)
    ms = settings.config.models.for_slot("mlp")
    aug = ms.augmentation.model_copy(update={"bootstrap": True, "mixup": True})
    ms = ms.model_copy(update={"augmentation": aug, "max_epochs": 3, "gpu": None})

    def build(i, k, p):
        return nn.Sequential(nn.Linear(i, 8), nn.Dropout(p), nn.Linear(8, k))

    f = trainer.train_one(build, x, y, inner, ms, device.pick(None, "off", False, False), 0)
    assert seen and set(seen) == {len(inner.fit)}  # resampled the fit rows, nothing else
    assert np.isfinite(f.history).all()


# ---------------------------------------------------------------- memmap
def test_memmap_export_reuse_and_prune(tmp_path):
    x = np.arange(12, dtype=np.float64).reshape(4, 3)
    p = memmap.export(x, tmp_path, "k1")
    m = memmap.open_ro(p)
    assert m.dtype == np.float16 and m.shape == (4, 3)
    assert memmap.rows(m, np.array([2, 0])).tolist() == [x[0].tolist(), x[2].tolist()]
    assert memmap.export(x * 0, tmp_path, "k1") == p  # a key is never rewritten
    assert memmap.rows(m, np.array([1]))[0, 0] == 3.0
    memmap.export(x, tmp_path, "k2")
    del m
    assert memmap.prune(tmp_path, keep={"k2"}) == ["k1"]
    assert [q.name for q in tmp_path.iterdir()] == ["k2.f16.npy"]


# ---------------------------------------------------------------- resources
def test_blackout_and_ram_guard(settings):
    cfg = settings.config.models.resources
    inside = datetime(2026, 11, 24, 23, 30, tzinfo=UTC)  # 18:30 ET
    outside = datetime(2026, 11, 25, 1, 0, tzinfo=UTC)  # 20:00 ET
    assert resources.in_blackout(inside, cfg.train_blackout_et)
    assert not resources.in_blackout(outside, cfg.train_blackout_et)
    with pytest.raises(resources.ResourceError, match="blackout"):
        resources.check_start(cfg, inside, free_ram=64 * resources.GB)
    with pytest.raises(resources.ResourceError, match="RAM"):
        resources.check_start(cfg, outside, free_ram=int(cfg.ram_cap_gb * resources.GB) - 1)
    resources.check_start(cfg, outside, free_ram=int(cfg.ram_cap_gb * resources.GB))


# ---------------------------------------------------------------- PP / EP
def test_stage_sizes():
    assert parallel.stage_sizes(16, [12, 8]) == [10, 6]
    assert parallel.stage_sizes(2, [12, 8]) == [1, 1]
    with pytest.raises(ValueError):
        parallel.stage_sizes(1, [12, 8])


def _layers(n=6, d=16):
    torch.manual_seed(0)
    return [nn.Sequential(nn.Linear(d, d), nn.GELU()) for _ in range(n)]


def _pp_parity(devs):
    layers = _layers()
    one = nn.Sequential(*copy.deepcopy(layers)).to(devs[0])
    pp = parallel.Pipeline(copy.deepcopy(layers), devs, [12, 8])
    x = torch.randn(32, 16)
    a, b = one(x.to(devs[0])), pp(x)
    a.sum().backward()
    b.sum().backward()
    assert torch.allclose(a.cpu(), b.cpu(), rtol=1e-5, atol=1e-6)
    ga = [p.grad.cpu() for p in one.parameters()]
    gb = [p.grad.cpu() for p in pp.parameters()]
    assert all(torch.allclose(u, v, rtol=1e-5, atol=1e-6) for u, v in zip(ga, gb, strict=True))
    return pp


def _ep_parity(devs):
    torch.manual_seed(0)
    gate, experts = nn.Linear(16, 2), [nn.Linear(16, 4) for _ in range(2)]
    one = parallel.Experts(copy.deepcopy(gate), copy.deepcopy(experts), devs[:1])
    ep = parallel.Experts(copy.deepcopy(gate), copy.deepcopy(experts), devs)
    x = torch.randn(64, 16)
    a, b = one(x), ep(x)
    a.sum().backward()
    b.sum().backward()
    assert torch.allclose(a.cpu(), b.cpu(), rtol=1e-5, atol=1e-6)
    for u, v in zip(one.parameters(), ep.parameters(), strict=True):
        assert torch.allclose(u.grad.cpu(), v.grad.cpu(), rtol=1e-5, atol=1e-6)
    return ep


def test_pp_and_ep_parity_on_cpu():
    _pp_parity(["cpu", "cpu"])
    _ep_parity(["cpu", "cpu"])


@pytest.mark.multigpu
@pytest.mark.skipif(not TWO_GPUS, reason="needs 2 CUDA GPUs")
def test_pp_and_ep_parity_across_both_gpus(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    pp = _pp_parity(["cuda:0", "cuda:1"])
    assert {p.device.index for p in pp.parameters()} == {0, 1}
    ep = _ep_parity(["cuda:0", "cuda:1"])
    assert {p.device.index for p in ep.experts.parameters()} == {0, 1}


# ---------------------------------------------------------------- two jobs at once (exit gate)
@pytest.mark.multigpu
@pytest.mark.slow
@pytest.mark.skipif(not TWO_GPUS, reason="needs 2 CUDA GPUs")
def test_two_toy_jobs_one_per_gpu_within_ram_cap(settings, tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 32))
    y = np.sign(np.round(x[:, 0]))
    p = memmap.export(np.c_[y, x], tmp_path, "toy")
    script = str(REPO_ROOT / "scripts" / "train_toy.py")
    jobs = [resources.launch([sys.executable, script, str(p)], gpu) for gpu in (0, 1)]
    outs = [j.communicate(timeout=600) for j in jobs]
    cap = settings.config.models.resources.ram_cap_gb
    for j, (out, err) in zip(jobs, outs, strict=True):
        assert j.returncode == 0, err
        r = json.loads(out.strip().splitlines()[-1])
        assert r["device"] == "cuda:0"  # each child sees only its own GPU
        assert r["best"] < r["loss0"]
        assert r["peak_rss_gb"] < cap


# ---------------------------------------------------------------- transform hook
def _rows():
    asof = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"], utc=True)
    return pd.DataFrame({"asof": asof, "asset_id": 1, "feature_name": "ret_63d",
                         "feature_version": 1, "value": [1.0, 2.0, 3.0]})  # fmt: skip


def test_identity_transform_makes_a_new_version():
    rows = _rows()
    out = transforms.run(transforms.Identity(), rows, rows["asof"] < "2020-01-03", 2)
    assert (out["feature_version"] == 2).all() and out["value"].tolist() == [1.0, 2.0, 3.0]
    assert (rows["feature_version"] == 1).all()  # input untouched
    with pytest.raises(ValueError, match="new version"):
        transforms.run(transforms.Identity(), rows, rows["asof"] < "2020-01-03", 1)


def test_transform_fit_sees_training_rows_only():
    class Demean:
        name = "demean"

        def fit(self, train):
            return train["value"].mean()

        def apply(self, rows, mu):
            return rows["value"] - mu

    rows = _rows()
    train = rows["asof"] < "2020-01-03"
    a = transforms.run(Demean(), rows, train, 2)
    later = rows.copy()
    later.loc[~train, "value"] = 1e6  # changing a post-training row
    b = transforms.run(Demean(), later, train, 2)
    assert a.loc[train, "value"].tolist() == b.loc[train, "value"].tolist() == [-0.5, 0.5]
