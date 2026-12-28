"""Model P4: Commodity tracker (Mixture of Experts with dilated TCN experts)."""

from src.models.p4.dataset import (
    COND_RAW_KEYS,
    P4Dataset,
    P4FeatureScaler,
    build_p4_batch_from_tables,
    extract_p4_features_at_time,
    get_p4_raw_keys,
    get_p4_upstream_keys,
    load_p4_config,
    make_synthetic_p4_dataset,
    slice_p4_dataset,
)
from src.models.p4.model import (
    CausalConv1d,
    DilatedTCNStack,
    DualHorizonTCNExpert,
    P4Model,
    P4Network,
    TCNResidualBlock,
    count_parameters,
)
from src.models.p4.score import score_p4
from src.models.p4.train import train_p4, train_smoke

__all__ = [
    "COND_RAW_KEYS",
    "CausalConv1d",
    "DilatedTCNStack",
    "DualHorizonTCNExpert",
    "P4Dataset",
    "P4FeatureScaler",
    "P4Model",
    "P4Network",
    "TCNResidualBlock",
    "build_p4_batch_from_tables",
    "count_parameters",
    "extract_p4_features_at_time",
    "get_p4_raw_keys",
    "get_p4_upstream_keys",
    "load_p4_config",
    "make_synthetic_p4_dataset",
    "score_p4",
    "slice_p4_dataset",
    "train_p4",
    "train_smoke",
]
