"""Phase 8b LLM model package (doc 08 §6, D-071, D-072)."""

from qt.models.llm.heads import (
    DeltaHead,
    DeltaOutputs,
    HeadsSpec,
    LanguageHeads,
    LanguageOutputs,
    LanguageTargets,
    delta_loss,
    language_loss,
    lm_loss,
)
from qt.models.llm.numeric import ContextMode, NumericBatch, NumericEmbedder, NumericSpec
from qt.models.llm.passes import NewsLLM, NewsLlmSpec
from qt.models.llm.trunk import DecoderBlock, DecoderTrunk, TrunkSpec

__all__ = [
    "ContextMode",
    "DecoderBlock",
    "DecoderTrunk",
    "DeltaHead",
    "DeltaOutputs",
    "HeadsSpec",
    "LanguageHeads",
    "LanguageOutputs",
    "LanguageTargets",
    "NewsLLM",
    "NewsLlmSpec",
    "NumericBatch",
    "NumericEmbedder",
    "NumericSpec",
    "TrunkSpec",
    "delta_loss",
    "language_loss",
    "lm_loss",
]
