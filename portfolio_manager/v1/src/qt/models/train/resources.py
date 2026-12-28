"""Start guards and GPU placement for training jobs (D-068 Q20/Q21).

A job may start only if: free RAM covers ``resources.ram_cap_gb``, it isn't inside the
``train_blackout_et`` window (features_daily → labels_daily), and its GPU has the VRAM it needs.
Jobs are pinned to a GPU with ``CUDA_VISIBLE_DEVICES``; inside the child that GPU is ``cuda:0``.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from datetime import datetime, time

import psutil

from qt.common.calendar import ET
from qt.common.config import ResourcesCfg

GB = 1024**3


class ResourceError(RuntimeError):
    pass


def in_blackout(now: datetime, window: Sequence[str]) -> bool:
    lo, hi = (time.fromisoformat(t) for t in window)
    t = now.astimezone(ET).time()
    return lo <= t < hi


def check_start(cfg: ResourcesCfg, now: datetime, free_ram: int | None = None) -> None:
    """Raise ResourceError if a training job may not start now."""
    if in_blackout(now, cfg.train_blackout_et):
        raise ResourceError(f"training blackout {cfg.train_blackout_et[0]}–"
                            f"{cfg.train_blackout_et[1]} ET (evening builds)")  # fmt: skip
    free = psutil.virtual_memory().available if free_ram is None else free_ram
    if free < cfg.ram_cap_gb * GB:
        raise ResourceError(f"free RAM {free / GB:.1f} GB < cap {cfg.ram_cap_gb} GB")


def check_vram(gpu: int, need_gb: float) -> None:
    import torch

    free, _ = torch.cuda.mem_get_info(gpu)
    if free < need_gb * GB:
        raise ResourceError(f"cuda:{gpu} has {free / GB:.1f} GB free < {need_gb} GB needed")


def check_vram_multi(gpus: Sequence[int], need_gb: float | Sequence[float]) -> None:
    """Verify free VRAM on each GPU in ``gpus``."""
    needs = (
        [float(need_gb)] * len(gpus)
        if isinstance(need_gb, (int, float))
        else [float(x) for x in need_gb]
    )
    if len(needs) != len(gpus):
        raise ValueError(f"need_gb length ({len(needs)}) != gpus length ({len(gpus)})")
    for gpu, req in zip(gpus, needs, strict=True):
        check_vram(int(gpu), req)


def peak_rss_gb() -> float:
    """This process's peak resident memory (Windows peak working set; current RSS elsewhere)."""
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / GB


def launch(args: Sequence[str], gpu: int | None) -> subprocess.Popen:
    """Start a job process pinned to one GPU (or none: CPU only)."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}
    return subprocess.Popen(list(args), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)  # fmt: skip


def launch_multi(
    worker_specs: Sequence[tuple[Sequence[str], int | None]],
) -> list[subprocess.Popen]:
    """Launch multiple GPU-pinned worker processes concurrently."""
    return [launch(args, gpu) for args, gpu in worker_specs]
