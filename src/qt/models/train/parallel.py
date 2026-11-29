"""Single-process model splits over both GPUs (D-068 Q8/Q22: no torch.distributed, native Windows).

- PP: a stack of layers cut into contiguous stages, one per device, sized by ``split_ratio``
  (12:8 = the 5070's and the 5060's VRAM). The activation hops device to device; autograd handles
  the backward across devices.
- EP: top-1 mixture of experts, experts placed round-robin on the devices. Tokens go to their
  expert's device and come back weighted by the gate.

The two cards have no peer access, so each hop stages through host RAM. Whether a split pays is
an EXP; the parity tests only prove it computes the same thing as one device.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def stage_sizes(n_layers: int, ratio: Sequence[int]) -> list[int]:
    """Layers per stage, proportional to ``ratio``, each stage at least one layer."""
    total = sum(ratio)
    sizes = [max(1, round(n_layers * r / total)) for r in ratio]
    sizes[-1] = n_layers - sum(sizes[:-1])
    if sizes[-1] < 1:
        raise ValueError(f"can't split {n_layers} layers by {list(ratio)}")
    return sizes


class Pipeline(nn.Module):
    def __init__(self, layers: Sequence[nn.Module], devices: Sequence[str], ratio: Sequence[int]):
        super().__init__()
        self.devices = [torch.device(d) for d in devices]
        sizes = stage_sizes(len(layers), ratio)
        stages, i = [], 0
        for n, dev in zip(sizes, self.devices, strict=True):
            stages.append(nn.Sequential(*layers[i:i + n]).to(dev))
            i += n
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage, dev in zip(self.stages, self.devices, strict=True):
            x = stage(x.to(dev))
        return x


class Experts(nn.Module):
    """Top-1 mixture of experts; the gate lives on ``devices[0]``, the output returns there."""

    def __init__(self, gate: nn.Module, experts: Sequence[nn.Module], devices: Sequence[str]):
        super().__init__()
        self.home = torch.device(devices[0])
        self.gate = gate.to(self.home)
        self.where = [torch.device(devices[i % len(devices)]) for i in range(len(experts))]
        self.experts = nn.ModuleList(e.to(d) for e, d in zip(experts, self.where, strict=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.home)
        p = torch.softmax(self.gate(x), dim=-1)
        w, k = p.max(dim=-1)
        out = None
        for i, (expert, dev) in enumerate(zip(self.experts, self.where, strict=True)):
            m = k == i
            if not m.any():
                continue
            y = expert(x[m].to(dev)).to(self.home)
            if out is None:
                out = x.new_zeros((x.shape[0], *y.shape[1:]))
            out = out.index_put((m.nonzero(as_tuple=True)[0],), y * w[m].unsqueeze(-1))
        return out
