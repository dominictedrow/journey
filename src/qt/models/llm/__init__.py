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
from qt.models.llm.infer import (
    ArticleDigest,
    DayDeltaResult,
    DominanceRiskEvent,
    aggregate_day_deltas,
    apply_delta_to_panel,
    decode_digest,
    detect_risk_events,
    filter_sources,
    fresh_catalyst_flag,
    sanitize_article_text,
    score_day,
)
from qt.models.llm.kv_cache import NaiveKVCache, PagedKVCache, forward_cached_step, greedy_decode
from qt.models.llm.numeric import ContextMode, NumericBatch, NumericEmbedder, NumericSpec
from qt.models.llm.passes import NewsLLM, NewsLlmSpec
from qt.models.llm.trunk import DecoderBlock, DecoderTrunk, TrunkSpec

__all__ = [
    "ArticleDigest",
    "ContextMode",
    "DayDeltaResult",
    "DecoderBlock",
    "DecoderTrunk",
    "DeltaHead",
    "DeltaOutputs",
    "DominanceRiskEvent",
    "HeadsSpec",
    "LanguageHeads",
    "LanguageOutputs",
    "LanguageTargets",
    "NaiveKVCache",
    "NewsLLM",
    "NewsLlmSpec",
    "NumericBatch",
    "NumericEmbedder",
    "NumericSpec",
    "PagedKVCache",
    "TrunkSpec",
    "aggregate_day_deltas",
    "apply_delta_to_panel",
    "decode_digest",
    "delta_loss",
    "detect_risk_events",
    "filter_sources",
    "forward_cached_step",
    "fresh_catalyst_flag",
    "greedy_decode",
    "language_loss",
    "lm_loss",
    "sanitize_article_text",
    "score_day",
]
