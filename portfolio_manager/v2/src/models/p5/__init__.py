"""Model P5: Fat cap tracker (MASTER-style market-guided stock transformer)."""

from src.models.p5.dataset import (
    COND_RAW_KEYS,
    P5Dataset,
    P5FeatureScaler,
    build_p5_batch_from_tables,
    extract_p5_features_at_time,
    get_p5_raw_keys,
    get_p5_upstream_keys,
    load_p5_config,
    make_synthetic_p5_dataset,
    slice_p5_dataset,
)
from src.models.p5.model import (
    MarketFeatureGate,
    MaskedMultiHeadSelfAttention,
    P5Model,
    P5Network,
    TemporalAttentionPool,
    TransformerEncoderBlock,
    count_parameters,
)
from src.models.p5.score import score_p5
from src.models.p5.train import train_p5, train_smoke

__all__ = [
    "COND_RAW_KEYS",
    "MarketFeatureGate",
    "MaskedMultiHeadSelfAttention",
    "P5Dataset",
    "P5FeatureScaler",
    "P5Model",
    "P5Network",
    "TemporalAttentionPool",
    "TransformerEncoderBlock",
    "build_p5_batch_from_tables",
    "count_parameters",
    "extract_p5_features_at_time",
    "get_p5_raw_keys",
    "get_p5_upstream_keys",
    "load_p5_config",
    "make_synthetic_p5_dataset",
    "score_p5",
    "slice_p5_dataset",
    "train_p5",
    "train_smoke",
]
