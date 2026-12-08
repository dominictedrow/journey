"""Device choice (CLAUDE.md: cuda, then mps, then cpu; fp32 on MPS; D-068 Q5/Q6).

``pick`` is pure: availability is passed in, so the MPS branch is unit-tested on a PC without a
Mac (the selection logic only, not an MPS run).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DevicePlan:
    device: str  # "cuda:0" | "mps" | "cpu"
    autocast: str | None  # "bfloat16" on CUDA, None elsewhere (fp32)
    compile: bool  # torch.compile only on CUDA
    fused_adamw: bool


def pick(gpu: int | None, compile_mode: str, cuda: bool, mps: bool, n_cuda: int = 1) -> DevicePlan:
    """``gpu`` is the slot's configured GPU (None = cpu). A configured GPU that doesn't exist
    falls back to the next device in the order, never to another CUDA index."""
    if gpu is not None and cuda and gpu < n_cuda:
        return DevicePlan(f"cuda:{gpu}", "bfloat16", compile_mode == "auto", True)
    if gpu is not None and mps:
        return DevicePlan("mps", None, False, False)
    return DevicePlan("cpu", None, False, False)


def detect(gpu: int | None, compile_mode: str) -> DevicePlan:
    import torch

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return pick(gpu, compile_mode, torch.cuda.is_available(), torch.backends.mps.is_available(),
                torch.cuda.device_count())  # fmt: skip
