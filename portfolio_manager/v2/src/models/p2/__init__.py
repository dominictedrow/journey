"""Model P2: International tracker (per-ETF GRU + Multi-Head GATv2)."""

from src.models.p2.dataset import (
    P2Dataset,
    P2FeatureScaler,
    build_p2_batch_from_tables,
    extract_p2_features_at_time,
    load_p2_config,
    make_synthetic_p2_dataset,
)
from src.models.p2.model import (
    GATv2Block,
    GATv2Layer,
    P2Model,
    P2Network,
    count_parameters,
)
from src.models.p2.score import score_p2
from src.models.p2.train import train_p2, train_smoke

__all__ = [
    "GATv2Block",
    "GATv2Layer",
    "P2Dataset",
    "P2FeatureScaler",
    "P2Model",
    "P2Network",
    "build_p2_batch_from_tables",
    "count_parameters",
    "extract_p2_features_at_time",
    "load_p2_config",
    "make_synthetic_p2_dataset",
    "score_p2",
    "train_p2",
    "train_smoke",
]
