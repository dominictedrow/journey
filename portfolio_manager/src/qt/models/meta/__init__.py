"""Phase 10a Meta Learner package (docs/components/10_meta_market.md §3, D-084)."""

from __future__ import annotations

from qt.models.meta.calibrate import (
    Isotonic1D,
    MetaCalibrator,
    Platt1D,
    compute_calibration_ece,
)
from qt.models.meta.data import (
    ASSET_CLASS_TO_ID,
    N_ASSET_CLASSES,
    MetaDayDataset,
    MetaDaySample,
    MetaScaler,
    OOFLeakError,
    VoteRow,
    build_day_sample,
    build_meta_dataset,
    collate_meta_days,
    load_oof_votes,
    validate_oof_vote_rows,
)
from qt.models.meta.job import (
    META_MODEL_NAME,
    FittedMetaSeed,
    IsotonicCalibrator,
    fit_meta,
    load_meta_artifacts,
    predict_day_scores,
    score_day,
)
from qt.models.meta.model import MetaEncoderBlock, MetaLearner, masked_huber_loss

__all__ = [
    "ASSET_CLASS_TO_ID",
    "META_MODEL_NAME",
    "N_ASSET_CLASSES",
    "FittedMetaSeed",
    "Isotonic1D",
    "IsotonicCalibrator",
    "MetaCalibrator",
    "MetaDayDataset",
    "MetaDaySample",
    "MetaEncoderBlock",
    "MetaLearner",
    "MetaScaler",
    "OOFLeakError",
    "Platt1D",
    "VoteRow",
    "build_day_sample",
    "build_meta_dataset",
    "collate_meta_days",
    "compute_calibration_ece",
    "fit_meta",
    "load_meta_artifacts",
    "load_oof_votes",
    "masked_huber_loss",
    "predict_day_scores",
    "score_day",
    "validate_oof_vote_rows",
]
