"""Model O2: Order book tracker (Dual-mode discrete-time fill-probability survival model)."""

from src.models.o2.dataset import (
    L1_FEAT_DIM,
    L2_FEAT_DIM,
    O2_MODEL_OUTPUTS,
    O2_SCORE_SLOTS,
    O2_UPSTREAM_MODELS,
    O2Dataset,
    O2FeatureScaler,
    build_o2_batch_from_tables,
    detect_order_book_mode,
    extract_o2_order_book_features_for_asset,
    load_o2_config,
    make_synthetic_o2_dataset,
)
from src.models.o2.model import (
    O2Model,
    O2Network,
    count_parameters,
    discrete_time_survival_loss,
)
from src.models.o2.score import score_o2
from src.models.o2.train import train_o2, train_smoke

__all__ = [
    "L1_FEAT_DIM",
    "L2_FEAT_DIM",
    "O2Dataset",
    "O2FeatureScaler",
    "O2Model",
    "O2Network",
    "O2_MODEL_OUTPUTS",
    "O2_SCORE_SLOTS",
    "O2_UPSTREAM_MODELS",
    "build_o2_batch_from_tables",
    "count_parameters",
    "detect_order_book_mode",
    "discrete_time_survival_loss",
    "extract_o2_order_book_features_for_asset",
    "load_o2_config",
    "make_synthetic_o2_dataset",
    "score_o2",
    "train_o2",
    "train_smoke",
]
