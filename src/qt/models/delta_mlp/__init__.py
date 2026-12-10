"""Stage B3 standalone price-modification MLP (``delta_mlp`` slot)."""

from qt.models.delta_mlp.data import (
    DeltaMlpDataset,
    DigestRow,
    compute_day_delta_targets,
    digest_vector_dim,
    encode_digest_record,
    fit_panel_feature_stats,
    load_preholdout_digests_by_day,
    mentioned_mask_for_tickers,
)
from qt.models.delta_mlp.model import DeltaMlp, DeltaMlpOutput, delta_mlp_loss

__all__ = [
    "DeltaMlp",
    "DeltaMlpDataset",
    "DeltaMlpOutput",
    "DigestRow",
    "compute_day_delta_targets",
    "delta_mlp_loss",
    "digest_vector_dim",
    "encode_digest_record",
    "fit_panel_feature_stats",
    "load_preholdout_digests_by_day",
    "mentioned_mask_for_tickers",
]
