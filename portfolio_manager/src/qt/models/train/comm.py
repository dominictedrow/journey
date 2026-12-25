"""Pinned host-RAM staging & async cross-GPU transfers for Windows multi-GPU (Stage B1).

Windows PyTorch has ``nccl=False`` and no CUDA P2P between asymmetric cards (RTX 5070 +
RTX 5060), so cross-GPU hops stage through host RAM (~6.2 GB/s). Reusing a bounded pool
of pinned host buffers with dedicated CUDA copy streams avoids per-microbatch pinned
allocations and keeps autograd intact across device boundaries.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any

import torch

MB = 1024 * 1024


class PinnedStagingPool:
    """Bounded reusable pool of pinned CPU staging tensors.

    Safe to call on CPU-only hosts: when CUDA is unavailable, buffers are plain CPU
    tensors so unit tests exercise the exact same staging code path.
    """

    def __init__(self, max_mb: int = 512) -> None:
        if max_mb <= 0:
            raise ValueError(f"max_mb must be positive, got {max_mb}")
        self.max_bytes = int(max_mb) * MB
        self._lock = threading.Lock()
        self._buckets: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = (
            defaultdict(list)
        )
        self._cached_bytes = 0
        self.hits = 0
        self.misses = 0

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return self._cached_bytes

    def acquire(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        key = (tuple(shape), dtype)
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket:
                buf = bucket.pop()
                self._cached_bytes -= buf.numel() * buf.element_size()
                self.hits += 1
                return buf
            self.misses += 1
        pin = torch.cuda.is_available()
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin)

    def release(self, buf: torch.Tensor) -> None:
        if buf.device.type != "cpu":
            return
        nbytes = buf.numel() * buf.element_size()
        if nbytes == 0 or nbytes > self.max_bytes:
            return
        key = (tuple(buf.shape), buf.dtype)
        with self._lock:
            if self._cached_bytes + nbytes > self.max_bytes:
                return
            self._buckets[key].append(buf)
            self._cached_bytes += nbytes

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._cached_bytes = 0


_STREAM_LOCK = threading.Lock()
_COPY_STREAMS: dict[int, torch.cuda.Stream] = {}
_DEFAULT_POOL: PinnedStagingPool | None = None


def default_staging_pool(max_mb: int = 512) -> PinnedStagingPool:
    """Return a process-wide default ``PinnedStagingPool``."""
    global _DEFAULT_POOL
    if _DEFAULT_POOL is None:
        _DEFAULT_POOL = PinnedStagingPool(max_mb=max_mb)
    return _DEFAULT_POOL


def get_copy_stream(device: torch.device) -> torch.cuda.Stream | None:
    """Return a cached non-default CUDA copy stream for ``device`` (or None on CPU)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = 0 if device.index is None else int(device.index)
    with _STREAM_LOCK:
        stream = _COPY_STREAMS.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _COPY_STREAMS[idx] = stream
        return stream


def _staged_cuda_copy(
    x: torch.Tensor,
    dst: torch.device,
    pool: PinnedStagingPool,
) -> torch.Tensor:
    """Copy a CUDA tensor from ``x.device`` to a different CUDA ``dst`` via pinned host RAM."""
    src = x.device
    x_c = x.contiguous()
    src_stream = get_copy_stream(src)
    dst_stream = get_copy_stream(dst)
    buf = pool.acquire(tuple(x_c.shape), x_c.dtype)
    try:
        if src_stream is not None:
            cur_src = torch.cuda.current_stream(src)
            src_stream.wait_stream(cur_src)
            x_c.record_stream(src_stream)
            with torch.cuda.stream(src_stream):
                buf.copy_(x_c, non_blocking=True)
            src_stream.synchronize()
        else:
            buf.copy_(x_c, non_blocking=False)

        out = torch.empty(x_c.shape, dtype=x_c.dtype, device=dst)
        if dst_stream is not None:
            cur_dst = torch.cuda.current_stream(dst)
            dst_stream.wait_stream(cur_dst)
            out.record_stream(dst_stream)
            with torch.cuda.stream(dst_stream):
                out.copy_(buf, non_blocking=True)
            cur_dst.wait_stream(dst_stream)
            # Ensure host buffer is not recycled before H2D finishes.
            dst_stream.synchronize()
        else:
            out.copy_(buf, non_blocking=False)
        return out
    finally:
        pool.release(buf)


class _PinnedTransferFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        dst: torch.device,
        pool: PinnedStagingPool,
    ) -> torch.Tensor:
        ctx.src = x.device
        ctx.pool = pool
        return _staged_cuda_copy(x.detach(), dst, pool)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        grad_in = _staged_cuda_copy(grad_output.detach(), ctx.src, ctx.pool)
        return grad_in, None, None


def transfer_tensor(
    x: torch.Tensor,
    dst: torch.device | str,
    *,
    pool: PinnedStagingPool | None = None,
    non_blocking: bool = True,
) -> torch.Tensor:
    """Transfer ``x`` to ``dst``, staging CUDA-to-CUDA hops through pinned host RAM.

    - Same device: returns ``x`` unchanged.
    - Different CUDA devices: uses ``PinnedStagingPool`` + dedicated copy streams,
      preserving autograd when ``x.requires_grad`` and grad mode is enabled.
    - CPU <-> CUDA or MPS: delegates to ``x.to(dst, non_blocking=non_blocking)``.
    """
    target = torch.device(dst)
    if x.device == target:
        return x
    if x.device.type == "cuda" and target.type == "cuda":
        staging = pool if pool is not None else default_staging_pool()
        if torch.is_grad_enabled() and x.requires_grad:
            return _PinnedTransferFn.apply(x, target, staging)
        return _staged_cuda_copy(x, target, staging)
    return x.to(target, non_blocking=non_blocking)
