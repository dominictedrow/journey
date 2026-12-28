"""Model P3: Crypto tracker (Pure PyTorch Mamba-style Selective State-Space Model)."""

from src.models.p3.dataset import (
    COND_RAW_KEYS,
    P3Dataset,
    P3FeatureScaler,
    build_p3_batch_from_tables,
    extract_p3_features_at_time,
    get_p3_raw_keys,
    load_p3_config,
    make_synthetic_p3_dataset,
)
from src.models.p3.model import (
    MambaEncoder,
    P3Model,
    P3Network,
    RMSNorm,
    SelectiveSSMBlock,
    count_parameters,
)
from src.models.p3.score import score_p3
from src.models.p3.train import train_p3, train_smoke

__all__ = [
    "COND_RAW_KEYS",
    "MambaEncoder",
    "P3Dataset",
    "P3FeatureScaler",
    "P3Model",
    "P3Network",
    "RMSNorm",
    "SelectiveSSMBlock",
    "build_p3_batch_from_tables",
    "count_parameters",
    "extract_p3_features_at_time",
    "get_p3_raw_keys",
    "load_p3_config",
    "make_synthetic_p3_dataset",
    "score_p3",
    "train_p3",
    "train_smoke",
]
