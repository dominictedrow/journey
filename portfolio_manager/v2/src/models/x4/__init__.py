"""Model X4: GDP projection (MIDAS regression with exponential Almon lag polynomials)."""

from src.models.x4.dataset import (
    X4_DAILY_SERIES,
    X4_ECONOMIES,
    X4_MONTHLY_SERIES,
    X4_QUARTERLY_SERIES,
    X4_X3_OUTPUTS,
    build_x4_dataset_from_tables,
    extract_x4_inputs_from_tables,
    inputs_to_x4_tensors,
)
from src.models.x4.model import (
    DEFAULT_X4_CONFIG_PATH,
    ExponentialAlmonLag,
    MIDASRegressionNet,
    X4GDPProjectionModel,
    load_x4_config,
)
from src.models.x4.score import score_x4, write_x4_scores
from src.models.x4.train import train_real, train_smoke

__all__ = [
    "DEFAULT_X4_CONFIG_PATH",
    "ExponentialAlmonLag",
    "MIDASRegressionNet",
    "X4GDPProjectionModel",
    "X4_DAILY_SERIES",
    "X4_ECONOMIES",
    "X4_MONTHLY_SERIES",
    "X4_QUARTERLY_SERIES",
    "X4_X3_OUTPUTS",
    "build_x4_dataset_from_tables",
    "extract_x4_inputs_from_tables",
    "inputs_to_x4_tensors",
    "load_x4_config",
    "score_x4",
    "train_real",
    "train_smoke",
    "write_x4_scores",
]
