"""Model N1: News filter (text encoder -> continuous relevance weight in [0, 1])."""

from src.models.n1.dataset import (
    N1_RAW_INPUT_KEYS,
    build_n1_dataset_from_tables,
    extract_n1_raw_inputs,
    synthesize_fake_relevance_labels,
    tokenize_hashed_texts,
)
from src.models.n1.model import (
    HashedTransformerTextEncoder,
    HFTextEncoder,
    N1Config,
    N1NewsFilterModel,
    N1NewsFilterNet,
    load_n1_config,
)
from src.models.n1.score import score_n1, write_n1_scores
from src.models.n1.train import train_real, train_smoke

__all__ = [
    "HFTextEncoder",
    "HashedTransformerTextEncoder",
    "N1Config",
    "N1NewsFilterModel",
    "N1NewsFilterNet",
    "N1_RAW_INPUT_KEYS",
    "build_n1_dataset_from_tables",
    "extract_n1_raw_inputs",
    "load_n1_config",
    "score_n1",
    "synthesize_fake_relevance_labels",
    "tokenize_hashed_texts",
    "train_real",
    "train_smoke",
    "write_n1_scores",
]
