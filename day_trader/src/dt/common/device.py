"""Device-agnostic PyTorch helpers (cuda -> mps -> cpu; fp32 forced on MPS)."""

from __future__ import annotations

import torch


def select_device(preferred: str | None = None) -> torch.device:
    """Select best available device: cuda -> mps -> cpu."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device: torch.device) -> torch.dtype:
    """Force float32 on MPS per GEMINI.md hard rule; float32 default everywhere."""
    if device.type == "mps":
        return torch.float32
    return torch.float32
