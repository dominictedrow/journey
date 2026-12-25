"""Unit & dual-GPU parity tests for Stage B1 infrastructure."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
import torch
from torch import nn

from qt.common import config
from qt.models.train.comm import PinnedStagingPool, transfer_tensor
from qt.models.train.device import resolve_devices
from qt.models.train.parallel import (
    ArticleParallelExperts,
    AsymmetricColumnParallelLinear,
    FoldWorkQueue,
    Pipeline,
    parse_gpu_list,
)


def test_resources_config_dual_gpu_defaults() -> None:
    settings = config.load()
    res = settings.config.models.resources
    assert res.pin_memory_mb == 512
    assert res.devices == [0, 1]


def test_resolve_devices_pure() -> None:
    assert resolve_devices([0, 1], cuda=True, mps=False, n_cuda=2) == ["cuda:0", "cuda:1"]
    assert resolve_devices([0, 1], cuda=True, mps=False, n_cuda=1) == ["cuda:0"]
    assert resolve_devices([1], cuda=True, mps=False, n_cuda=1) == ["cpu"]
    assert resolve_devices([0], cuda=False, mps=True, n_cuda=0) == ["mps"]
    assert resolve_devices([0], cuda=False, mps=False, n_cuda=0) == ["cpu"]


def test_pinned_staging_pool_reuse_and_cap() -> None:
    pool = PinnedStagingPool(max_mb=1)
    a = pool.acquire((64, 64), torch.float32)
    assert pool.misses == 1 and pool.hits == 0
    pool.release(a)
    assert pool.cached_bytes == 64 * 64 * 4
    b = pool.acquire((64, 64), torch.float32)
    assert pool.hits == 1
    assert b.data_ptr() == a.data_ptr()
    # Oversized buffer (> 1 MB) is never cached.
    big = pool.acquire((1024, 1024), torch.float32)
    pool.release(big)
    assert pool.cached_bytes == 0
    pool.clear()


def test_article_parallel_experts_parity_and_export() -> None:
    torch.manual_seed(0)
    e0_ref = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4))
    e1_ref = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4))
    e0 = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4))
    e1 = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4))
    e0.load_state_dict(e0_ref.state_dict())
    e1.load_state_dict(e1_ref.state_dict())

    devices = (
        ["cuda:0", "cuda:1"] if torch.cuda.is_available() and torch.cuda.device_count() >= 2
        else ["cpu", "cpu"]
    )
    pool = PinnedStagingPool(max_mb=16)
    ep = ArticleParallelExperts([e0, e1], devices=devices, staging_pool=pool)

    x_cpu = torch.randn(10, 8)
    routes = torch.tensor([0, 1, 0, 0, 1, 1, 0, 1, 0, 1], dtype=torch.long)

    # Reference on CPU
    ref_out = torch.zeros(10, 4)
    for idx in range(10):
        fn = e0_ref if routes[idx] == 0 else e1_ref
        ref_out[idx] = fn(x_cpu[idx : idx + 1]).squeeze(0)

    x_dev = x_cpu.to(devices[0]).requires_grad_(True)
    y = ep(x_dev, routes)
    assert y.device == torch.device(devices[0])
    torch.testing.assert_close(y.detach().cpu(), ref_out, atol=1e-3, rtol=1e-3)

    # Verify autograd flows back through both experts across devices.
    y.sum().backward()
    assert x_dev.grad is not None and torch.isfinite(x_dev.grad).all()
    assert all(p.grad is not None for p in ep.parameters())

    sd = ep.export_single_device_state_dict()
    assert all(v.device.type == "cpu" for v in sd.values())


def test_asymmetric_column_parallel_linear_parity_and_merge() -> None:
    torch.manual_seed(7)
    ref = nn.Linear(16, 20)
    devices = (
        ["cuda:0", "cuda:1"] if torch.cuda.is_available() and torch.cuda.device_count() >= 2
        else ["cpu", "cpu"]
    )
    pool = PinnedStagingPool(max_mb=16)
    tp = AsymmetricColumnParallelLinear(16, 20, devices=devices, ratio=(62, 38), staging_pool=pool)
    tp.load_from_linear(ref)

    x = torch.randn(6, 16)
    y_ref = ref(x)
    y_tp = tp(x.to(devices[0]))
    torch.testing.assert_close(y_tp.detach().cpu(), y_ref, atol=1e-3, rtol=1e-3)

    merged = nn.Linear(16, 20)
    merged.load_state_dict(tp.export_single_device_state_dict())
    torch.testing.assert_close(merged(x), y_ref, atol=1e-6, rtol=1e-6)


def test_pipeline_pinned_parity_and_export() -> None:
    torch.manual_seed(3)
    layers_ref = [nn.Linear(8, 8) for _ in range(4)]
    layers_pp = [nn.Linear(8, 8) for _ in range(4)]
    for a, b in zip(layers_ref, layers_pp, strict=True):
        b.load_state_dict(a.state_dict())

    devices = (
        ["cuda:0", "cuda:1"] if torch.cuda.is_available() and torch.cuda.device_count() >= 2
        else ["cpu", "cpu"]
    )
    pool = PinnedStagingPool(max_mb=16)
    pp = Pipeline(layers_pp, devices=devices, ratio=[12, 8], staging_pool=pool)
    ref_seq = nn.Sequential(*layers_ref)

    x = torch.randn(5, 8)
    y_ref = ref_seq(x)
    y_pp = pp(x.to(devices[0]))
    torch.testing.assert_close(y_pp.detach().cpu(), y_ref, atol=1e-3, rtol=1e-3)

    sd = pp.export_single_device_state_dict()
    assert all(v.device.type == "cpu" for v in sd.values())


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.device_count() >= 2),
    reason="requires 2 CUDA GPUs",
)
def test_transfer_tensor_dual_cuda_autograd() -> None:
    pool = PinnedStagingPool(max_mb=16)
    x = torch.randn(4, 16, device="cuda:0", requires_grad=True)
    y = transfer_tensor(x, "cuda:1", pool=pool)
    assert y.device == torch.device("cuda:1")
    loss = (y * 2.0).sum()
    loss.backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


def test_fold_work_queue_atomic_and_stale_recovery(tmp_path: Path) -> None:
    q = FoldWorkQueue(tmp_path / "ckpt", list(range(12)), done_suffix=".npy")
    claimed: list[int] = []
    lock = threading.Lock()

    def _worker() -> None:
        while (fid := q.claim_next()) is not None:
            with lock:
                claimed.append(fid)
            q.done_path(fid).write_bytes(b"ok")
            q.release(fid)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(claimed) == list(range(12))
    assert q.pending_ids() == []

    # Stale PID recovery test
    q2 = FoldWorkQueue(tmp_path / "ckpt2", [0, 1], done_suffix=".npy")
    q2.claim_path(0).write_text("999999999", encoding="utf-8")
    fid = q2.claim_next()
    assert fid == 0
    q2.mark_skipped(0, "empty")
    assert q2.is_finished(0)
    assert q2.pending_ids() == [1]


def test_parse_gpu_list() -> None:
    assert parse_gpu_list(None) is None
    assert parse_gpu_list("") is None
    assert parse_gpu_list("0,1") == [0, 1]
    assert parse_gpu_list(" 1, 0, 1 ") == [1, 0]
    with pytest.raises(ValueError):
        parse_gpu_list("-1")
