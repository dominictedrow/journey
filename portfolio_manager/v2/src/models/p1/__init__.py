"""Model P1: S&P 500 Tracker (TimeXer)."""

from src.models.p1.dataset import (
    P1_RAW_INPUT_KEYS,
    build_p1_dataset_from_tables,
    extract_p1_raw_inputs_from_series,
    raw_inputs_to_tensors,
)
from src.models.p1.model import (
    P1TimeXerModel,
    ScalerState,
    TimeXerConfig,
    TimeXerNet,
    load_p1_config,
)
from src.models.p1.score import score_p1, write_p1_scores
from src.models.p1.train import train_real, train_smoke

__all__ = [
    "P1_RAW_INPUT_KEYS",
    "P1TimeXerModel",
    "ScalerState",
    "TimeXerConfig",
    "TimeXerNet",
    "build_p1_dataset_from_tables",
    "extract_p1_raw_inputs_from_series",
    "load_p1_config",
    "raw_inputs_to_tensors",
    "score_p1",
    "train_real",
    "train_smoke",
    "write_p1_scores",
]
