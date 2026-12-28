"""Model X3: Global health score (Masked Autoencoder + PCA shrinkage)."""

from src.models.x3.dataset import (
    X3_DEFAULT_REFERENCE_FIELD,
    X3_ECONOMIES,
    X3_INTL_ETFS,
    X3_OUTPUT_NAMES,
    X3_RAW_KEYS,
    X3_UPSTREAM_SCORES,
    build_x3_dataset_from_tables,
    extract_x3_inputs_from_tables,
    inputs_to_x3_tensors,
    x3_feature_names,
)
from src.models.x3.model import (
    DEFAULT_X3_CONFIG_PATH,
    GlobalHealthMAENet,
    X3GlobalHealthModel,
    X3ScalerState,
    X3ShrinkState,
    load_x3_config,
)
from src.models.x3.score import score_x3, write_x3_scores
from src.models.x3.train import train_real, train_smoke

__all__ = [
    "DEFAULT_X3_CONFIG_PATH",
    "GlobalHealthMAENet",
    "X3GlobalHealthModel",
    "X3ScalerState",
    "X3ShrinkState",
    "X3_DEFAULT_REFERENCE_FIELD",
    "X3_ECONOMIES",
    "X3_INTL_ETFS",
    "X3_OUTPUT_NAMES",
    "X3_RAW_KEYS",
    "X3_UPSTREAM_SCORES",
    "build_x3_dataset_from_tables",
    "extract_x3_inputs_from_tables",
    "inputs_to_x3_tensors",
    "load_x3_config",
    "score_x3",
    "train_real",
    "train_smoke",
    "write_x3_scores",
    "x3_feature_names",
]
