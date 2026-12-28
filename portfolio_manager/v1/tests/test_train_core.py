"""Phase 7 step 3: shared trainer core (device, scaler, inner split, calibration, loop)."""

from datetime import date

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from qt.common.config import HoldoutCfg  # noqa: E402
from qt.models.train import calibrate, device, trainer  # noqa: E402
from qt.models.train.scaler import Scaler  # noqa: E402
from qt.models.train.split import inner_split  # noqa: E402
from qt.validation.holdout import HoldoutError  # noqa: E402

HOLD = HoldoutCfg(start=date(2025, 12, 1))
CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------- device
def test_pick_order():
    p = device.pick(0, "auto", cuda=True, mps=True)
    assert (p.device, p.autocast, p.compile, p.fused_adamw) == ("cuda:0", "bfloat16", True, True)
    assert device.pick(1, "off", cuda=True, mps=False, n_cuda=2).compile is False
    assert device.pick(None, "auto", cuda=True, mps=True).device == "cpu"


def test_pick_mps_selection_only():
    """Selection logic for the Mac path (not an MPS run): fp32, eager, no fused AdamW."""
    p = device.pick(0, "auto", cuda=False, mps=True)
    assert (p.device, p.autocast, p.compile, p.fused_adamw) == ("mps", None, False, False)
    # a configured GPU index that doesn't exist falls back down the order, never to cuda:0
    assert device.pick(1, "auto", cuda=True, mps=False, n_cuda=1).device == "cpu"


# ---------------------------------------------------------------- scaler
def test_scaler_fits_on_train_rows_only():
    x = np.r_[np.zeros((50, 1)), np.full((50, 1), 10.0)]
    train = Scaler.fit(x[:60])
    leaky = Scaler.fit(x)
    assert train.mean[0] == pytest.approx(10 / 6)
    assert leaky.mean[0] != pytest.approx(train.mean[0])  # fitting on everything would differ


def test_scaler_constant_nan_and_roundtrip(tmp_path):
    x = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, np.nan]])
    s = Scaler.fit(x)
    z = s.transform(np.array([[2.0, 5.0, np.nan]]))
    assert z.dtype == np.float32 and z.tolist() == [[0.0, 0.0, 0.0]]
    s.save(tmp_path / "s.npz")
    s2 = Scaler.load(tmp_path / "s.npz")
    assert np.array_equal(s2.mean, s.mean) and np.array_equal(s2.std, s.std)


# ---------------------------------------------------------------- inner split
def _dates(n, h=0):
    d = np.datetime64("2020-01-01") + np.arange(n).astype("timedelta64[D]")
    return d, d + np.timedelta64(h, "D")


def test_inner_split_order_and_purge():
    dec, kn = _dates(100, h=3)
    inn = inner_split(dec, kn, np.arange(100), 0.2, 0.1, HOLD)
    assert dec[inn.fit].max() < dec[inn.val].min() <= dec[inn.val].max() < dec[inn.cal].min()
    assert kn[inn.fit].max() < dec[inn.val].min()  # fit labels close before val starts
    assert kn[inn.val].max() < dec[inn.cal].min()
    assert len(inn.cal) == 10 and len(inn.fit) == 100 - 20 - 10 - 3


def test_inner_split_refuses_holdout():
    d = np.array(["2025-11-29", "2025-11-30", "2025-12-01"], dtype="datetime64[D]")
    with pytest.raises(HoldoutError):
        inner_split(d, d + np.timedelta64(1, "D"), np.arange(3), 0.3, 0.0, HOLD)


# ---------------------------------------------------------------- calibration
def test_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(4000, 3))
    p = np.exp(true) / np.exp(true).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=r) for r in p])
    t = calibrate.fit_temperature(true * 3.0, y)  # over-confident by 3x
    assert t == pytest.approx(3.0, rel=0.15)
    assert np.allclose(calibrate.apply_temperature(true * 3, t).sum(1), 1)


# ---------------------------------------------------------------- loop
def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4)) * 5 + 3
    y = np.where(x[:, 0] > 3.5, 1, np.where(x[:, 0] < 2.5, -1, 0))
    dec, kn = _dates(n, h=1)
    return x, y, inner_split(dec, kn, np.arange(n), 0.15, 0.1, HOLD)


def _mlp(d, k, p):
    return nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Dropout(p), nn.Linear(32, k))


def _ms(settings, **kw):
    base = settings.config.models.for_slot("mlp").model_copy(
        update={"max_epochs": 40, "batch_size": 64, "lr": 1e-2, "gpu": None, **kw})
    return base


def _run(settings, plan, **kw):
    x, y, inn = _toy()
    return trainer.train_one(_mlp, x, y, inn, _ms(settings, **kw), plan, seed=1), x, y, inn


def test_toy_trains_on_cpu_and_calibrates(settings, tmp_path):
    plan = device.pick(None, "auto", cuda=False, mps=False)
    f, x, y, inn = _run(settings, plan)
    assert f.history[f.best_epoch] < f.history[0]
    acc = (f.predict(x[inn.val]).argmax(1) == y[inn.val] + 1).mean()
    assert acc > 0.8
    assert f.temperature is not None and f.temperature > 0  # the mlp slot calibrates by temperature
    f.save(tmp_path / "m")
    assert {p.name for p in (tmp_path / "m").iterdir()} == {
        "weights.pt", "scaler.npz", "calibration.json"}


def test_same_seed_is_deterministic_on_cpu(settings):
    plan = device.pick(None, "off", cuda=False, mps=False)
    a, x, *_ = _run(settings, plan, max_epochs=3)
    b, *_ = _run(settings, plan, max_epochs=3)
    assert np.array_equal(a.predict(x), b.predict(x))


def test_early_stopping_and_isotonic(settings):
    plan = device.pick(None, "off", cuda=False, mps=False)
    f, x, *_ = _run(settings, plan, lr=1e-9, patience=2, calibration="isotonic")
    assert len(f.history) <= f.best_epoch + 1 + 2  # stopped after `patience` bad epochs
    assert f.iso is not None
    p = f.p_up(x)
    assert ((p >= 0) & (p <= 1)).all()


def test_seed_ensemble(settings):
    plan = device.pick(None, "off", cuda=False, mps=False)
    x, y, inn = _toy()
    fits = trainer.train_seeds(_mlp, x, y, inn, _ms(settings, max_epochs=2, seeds=3), plan)
    assert len(fits) == 3
    p = trainer.predict_ensemble(fits, x)
    assert p.shape == (len(x), 3) and np.allclose(p.sum(1), 1)


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("gpu", [0, 1])
def test_toy_trains_on_each_cuda_device(settings, gpu):
    if gpu >= torch.cuda.device_count():
        pytest.skip("GPU not present")
    plan = device.detect(gpu, "off")
    f, x, y, inn = _run(settings, plan)
    assert f.device == f"cuda:{gpu}" and f.history[f.best_epoch] < f.history[0]


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_toy_trains_compiled_on_cuda(settings):
    plan = device.detect(0, "auto")
    f, *_ = _run(settings, plan, max_epochs=5)
    assert f.compiled
