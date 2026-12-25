"""#9 CGCMA: Causal Lag-Gated Cross-Modal Attention with zero-value null-event sink."""

from dt.models.cgcma.model import (
    Cgcma,
    CgcmaForward,
    LagGatedCrossModalAttention,
    deduplicate_events,
)

__all__ = [
    "Cgcma",
    "CgcmaForward",
    "LagGatedCrossModalAttention",
    "deduplicate_events",
]
