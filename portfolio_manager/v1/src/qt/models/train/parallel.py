"""Single-process & multi-process GPU parallelism for native Windows (D-068 Q8/Q22; Stage B1).

Implements the three hardware-matched modes for asymmetric dual-GPU Windows (RTX 5070 12 GB +
RTX 5060 8 GB, ``nccl=False``, ``P2P=False``):

- **FoldWorkQueue**: lock-free NTFS/POSIX atomic file-claim queue for 2 worker processes
  (``CUDA_VISIBLE_DEVICES=0`` and ``1``) pulling walk-forward folds into atomic checkpoint files
  with zero PCIe overhead and automatic 62%/38% dynamic load balancing.
- **ArticleParallelExperts**: deterministic domain-routed Expert Parallelism (e.g., Stock/EDGAR
  on ``cuda:0``, Crypto on ``cuda:1``), 1 pinned host-RAM hop per batch, zero router collapse.
- **Pipeline / AsymmetricColumnParallelLinear**: pinned host-RAM PP and asymmetric TP backed by
  ``PinnedStagingPool`` + async copy streams, with unified single-GPU checkpoint export.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psutil
import torch
from torch import nn

from qt.models.train.comm import PinnedStagingPool, transfer_tensor


def stage_sizes(n_layers: int, ratio: Sequence[int]) -> list[int]:
    """Layers per stage, proportional to ``ratio``, each stage at least one layer."""
    total = sum(ratio)
    sizes = [max(1, round(n_layers * r / total)) for r in ratio]
    sizes[-1] = n_layers - sum(sizes[:-1])
    if sizes[-1] < 1:
        raise ValueError(f"can't split {n_layers} layers by {list(ratio)}")
    return sizes


def export_cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Export any single- or multi-device module's state_dict onto CPU tensors."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


class Pipeline(nn.Module):
    """Contiguous layer stages placed across ``devices`` using pinned host-RAM hops."""

    def __init__(
        self,
        layers: Sequence[nn.Module],
        devices: Sequence[str],
        ratio: Sequence[int],
        *,
        staging_pool: PinnedStagingPool | None = None,
    ):
        super().__init__()
        self.devices = [torch.device(d) for d in devices]
        self.staging_pool = staging_pool
        sizes = stage_sizes(len(layers), ratio)
        stages, i = [], 0
        for n, dev in zip(sizes, self.devices, strict=True):
            stages.append(nn.Sequential(*layers[i : i + n]).to(dev))
            i += n
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage, dev in zip(self.stages, self.devices, strict=True):
            x = stage(transfer_tensor(x, dev, pool=self.staging_pool))
        return x

    def export_single_device_state_dict(self) -> dict[str, torch.Tensor]:
        """Export unified CPU state_dict compatible with a single-device ``Pipeline``."""
        return export_cpu_state_dict(self)


class Experts(nn.Module):
    """Top-1 mixture of experts; the gate lives on ``devices[0]``, the output returns there."""

    def __init__(
        self,
        gate: nn.Module,
        experts: Sequence[nn.Module],
        devices: Sequence[str],
        *,
        staging_pool: PinnedStagingPool | None = None,
    ):
        super().__init__()
        self.home = torch.device(devices[0])
        self.staging_pool = staging_pool
        self.gate = gate.to(self.home)
        self.where = [torch.device(devices[i % len(devices)]) for i in range(len(experts))]
        self.experts = nn.ModuleList(e.to(d) for e, d in zip(experts, self.where, strict=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = transfer_tensor(x, self.home, pool=self.staging_pool)
        p = torch.softmax(self.gate(x), dim=-1)
        w, k = p.max(dim=-1)
        out = None
        for i, (expert, dev) in enumerate(zip(self.experts, self.where, strict=True)):
            m = k == i
            if not m.any():
                continue
            y_dev = expert(transfer_tensor(x[m], dev, pool=self.staging_pool))
            y = transfer_tensor(y_dev, self.home, pool=self.staging_pool)
            if out is None:
                out = x.new_zeros((x.shape[0], *y.shape[1:]))
            out = out.index_put((m.nonzero(as_tuple=True)[0],), y * w[m].unsqueeze(-1))
        return out


class ArticleParallelExperts(nn.Module):
    """Deterministic domain-routed Expert Parallelism (1 pinned host-RAM hop/batch).

    Unlike token-level MoE, each sample (article) is routed deterministically via
    ``route_ids`` (``0 .. len(experts) - 1``) to its domain expert's device, avoiding
    router collapse and minimizing cross-GPU traffic on non-P2P Windows PCIe links.
    """

    def __init__(
        self,
        experts: Sequence[nn.Module],
        devices: Sequence[str],
        *,
        staging_pool: PinnedStagingPool | None = None,
    ) -> None:
        super().__init__()
        if not experts:
            raise ValueError("experts must be non-empty")
        if not devices:
            raise ValueError("devices must be non-empty")
        self.home = torch.device(devices[0])
        self.staging_pool = staging_pool
        self.where = [torch.device(devices[i % len(devices)]) for i in range(len(experts))]
        self.experts = nn.ModuleList(e.to(d) for e, d in zip(experts, self.where, strict=True))

    def forward(
        self,
        x: torch.Tensor,
        route_ids: torch.Tensor,
        **extra_tensors: torch.Tensor,
    ) -> torch.Tensor:
        """Route rows of ``x`` (and any aligned ``extra_tensors``) by ``route_ids``."""
        if route_ids.ndim != 1 or route_ids.shape[0] != x.shape[0]:
            raise ValueError(
                f"route_ids shape {tuple(route_ids.shape)} does not match batch {x.shape[0]}"
            )
        route_cpu = route_ids.detach().to("cpu")
        out: torch.Tensor | None = None
        for i, (expert, dev) in enumerate(zip(self.experts, self.where, strict=True)):
            idx = (route_cpu == i).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            idx_x = idx.to(x.device)
            x_i = transfer_tensor(x.index_select(0, idx_x), dev, pool=self.staging_pool)
            kw_i = {
                k: transfer_tensor(v.index_select(0, idx.to(v.device)), dev, pool=self.staging_pool)
                for k, v in extra_tensors.items()
            }
            y_dev = expert(x_i, **kw_i) if kw_i else expert(x_i)
            y_home = transfer_tensor(y_dev, self.home, pool=self.staging_pool)
            if out is None:
                out = torch.zeros(
                    (x.shape[0], *y_home.shape[1:]),
                    dtype=y_home.dtype,
                    device=self.home,
                )
            out = out.index_copy(0, idx.to(self.home), y_home)
        if out is None:
            raise ValueError("route_ids matched zero experts")
        return out

    def export_single_device_state_dict(self) -> dict[str, torch.Tensor]:
        """Export all expert weights onto CPU for unified single-device reload."""
        return export_cpu_state_dict(self)


class AsymmetricColumnParallelLinear(nn.Module):
    """Column-sharded linear layer across asymmetric GPUs with unified CPU export."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        devices: Sequence[str],
        ratio: Sequence[int] = (62, 38),
        *,
        bias: bool = True,
        staging_pool: PinnedStagingPool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.devices = [torch.device(d) for d in devices]
        self.home = self.devices[0]
        self.staging_pool = staging_pool
        self.shard_sizes = stage_sizes(out_features, ratio[: len(self.devices)])
        self.shards = nn.ModuleList(
            nn.Linear(in_features, sz, bias=bias).to(dev)
            for sz, dev in zip(self.shard_sizes, self.devices, strict=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for shard, dev in zip(self.shards, self.devices, strict=True):
            x_d = transfer_tensor(x, dev, pool=self.staging_pool)
            y_d = shard(x_d)
            parts.append(transfer_tensor(y_d, self.home, pool=self.staging_pool))
        return torch.cat(parts, dim=-1)

    def load_from_linear(self, linear: nn.Linear) -> None:
        """Copy weights/bias from a single unsharded ``nn.Linear`` into the shards."""
        with torch.no_grad():
            offset = 0
            for shard, sz, dev in zip(self.shards, self.shard_sizes, self.devices, strict=True):
                shard.weight.copy_(linear.weight[offset : offset + sz].to(dev))
                if linear.bias is not None and shard.bias is not None:
                    shard.bias.copy_(linear.bias[offset : offset + sz].to(dev))
                offset += sz

    def export_single_device_state_dict(self) -> dict[str, torch.Tensor]:
        """Merge sharded weights/bias into a standard single ``nn.Linear`` state_dict."""
        w = torch.cat([s.weight.detach().cpu() for s in self.shards], dim=0)
        sd: dict[str, torch.Tensor] = {"weight": w}
        if self.shards[0].bias is not None:
            sd["bias"] = torch.cat([s.bias.detach().cpu() for s in self.shards], dim=0)
        return sd


class FoldWorkQueue:
    """Atomic filesystem work queue for multi-GPU fold workers (Windows & POSIX safe).

    Uses ``os.open(..., os.O_CREAT | os.O_EXCL | os.O_WRONLY)`` so two worker processes
    never claim the same fold. Automatically recovers claims held by dead PIDs.
    """

    def __init__(
        self,
        ckpt_dir: Path,
        fold_ids: Sequence[int],
        *,
        done_suffix: str = ".npy",
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.fold_ids = [int(f) for f in fold_ids]
        self.done_suffix = done_suffix

    def done_path(self, fold_id: int) -> Path:
        return self.ckpt_dir / f"fold_{int(fold_id):03d}{self.done_suffix}"

    def skip_path(self, fold_id: int) -> Path:
        return self.ckpt_dir / f"fold_{int(fold_id):03d}.skipped"

    def claim_path(self, fold_id: int) -> Path:
        return self.ckpt_dir / f"fold_{int(fold_id):03d}.claim"

    def is_finished(self, fold_id: int) -> bool:
        return self.done_path(fold_id).exists() or self.skip_path(fold_id).exists()

    def pending_ids(self) -> list[int]:
        return [fid for fid in self.fold_ids if not self.is_finished(fid)]

    def _clear_if_stale(self, cpath: Path) -> bool:
        """Remove a claim file if its owner PID is no longer alive."""
        try:
            raw = cpath.read_text(encoding="utf-8").strip()
            owner_pid = int(raw.split(":")[0]) if raw else -1
        except (OSError, ValueError):
            return False
        if owner_pid > 0 and owner_pid != os.getpid() and not psutil.pid_exists(owner_pid):
            try:
                cpath.unlink()
                return True
            except OSError:
                return False
        return False

    def claim_next(self) -> int | None:
        """Atomically claim the next unfinished, unclaimed fold ID, or return None."""
        pid_tag = f"{os.getpid()}".encode()
        for fid in self.fold_ids:
            if self.is_finished(fid):
                continue
            cpath = self.claim_path(fid)
            for _attempt in range(2):
                try:
                    fd = os.open(str(cpath), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    if not self._clear_if_stale(cpath):
                        break
                    continue
                try:
                    os.write(fd, pid_tag)
                finally:
                    os.close(fd)
                # Re-check in case another worker finished right before we created the claim.
                if self.is_finished(fid):
                    self.release(fid)
                    break
                return fid
        return None

    def release(self, fold_id: int) -> None:
        """Release a fold claim file (Windows-safe if another worker is reading it)."""
        cpath = self.claim_path(fold_id)
        for _ in range(5):
            try:
                cpath.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                import time

                time.sleep(0.01)
        try:
            cpath.unlink(missing_ok=True)
        except OSError:
            pass

    def mark_skipped(self, fold_id: int, reason: str = "skipped") -> None:
        """Persist a skip marker atomically and release the claim."""
        spath = self.skip_path(fold_id)
        tmp = spath.with_name(spath.name + f".tmp{os.getpid()}")
        tmp.write_text(reason, encoding="utf-8")
        tmp.replace(spath)
        self.release(fold_id)


def parse_gpu_list(raw: str | None) -> list[int] | None:
    """Parse a comma-separated GPU list like ``'0,1'`` into ``[0, 1]``."""
    if raw is None or not raw.strip():
        return None
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        g = int(s)
        if g < 0:
            raise ValueError(f"GPU index must be non-negative, got {g}")
        if g not in out:
            out.append(g)
    return out or None


def run_worker_processes(
    worker_specs: Sequence[tuple[Sequence[str], int | None]],
) -> list[dict[str, Any]]:
    """Spawn GPU-pinned workers, wait for completion, and raise if any fail."""
    from qt.models.train.resources import launch

    procs = [(gpu, launch(cmd, gpu)) for cmd, gpu in worker_specs]
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for gpu, proc in procs:
        stdout, stderr = proc.communicate()
        results.append(
            {
                "gpu": gpu,
                "returncode": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
            }
        )
        if proc.returncode != 0:
            tail = (stderr or stdout or "")[-2000:]
            errors.append(f"gpu={gpu} rc={proc.returncode}: {tail}")
    if errors:
        raise RuntimeError("dual-GPU worker(s) failed:\n" + "\n".join(errors))
    return results
