"""Model N2: Market decider (hierarchical Transformer with N1 relevance weighting)."""

from src.models.n2.dataset import (
    N2_RAW_INPUT_KEYS,
    N2_SCORE_KEYS,
    align_articles_and_n1_scores,
    build_decider_labels,
    build_n2_dataset_from_tables,
    collate_n2_windows,
    decide_market_regime,
    extract_n2_inputs,
)
from src.models.n2.model import (
    HierarchicalMarketDeciderNet,
    N2Config,
    N2MarketDeciderModel,
    load_n2_config,
)
from src.models.n2.score import score_n2, write_n2_scores
from src.models.n2.train import train_real, train_smoke

__all__ = [
    "HierarchicalMarketDeciderNet",
    "N2Config",
    "N2MarketDeciderModel",
    "N2_RAW_INPUT_KEYS",
    "N2_SCORE_KEYS",
    "align_articles_and_n1_scores",
    "build_decider_labels",
    "build_n2_dataset_from_tables",
    "collate_n2_windows",
    "decide_market_regime",
    "extract_n2_inputs",
    "load_n2_config",
    "score_n2",
    "train_real",
    "train_smoke",
    "write_n2_scores",
]
