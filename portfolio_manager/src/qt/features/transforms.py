"""Transform hook (component doc 07 §7, D-068 Q19).

A data transform turns feature rows into a NEW feature version: raw tables and existing
versions are never touched. It is fit on a fold's training rows only, then applied to any rows.
Phase 7 ships the hook and the identity transform; Phase 9c adds Tier 1–3 data transforms and
registers them in :data:`TRANSFORMS`.

Rows are long-form: ``asof, asset_id, feature_name, feature_version, value``.
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd

from qt.features.transform_tier1 import (
    MacroAnchorScaleTransform,
    OhlcChartImageTransform,
    PeriodicEncodingTransform,
    QuantileRankGaussTransform,
    SoftRegimeNormTransform,
)
from qt.features.transform_tier2 import (
    GafTransform,
    MtfTransform,
    RecurrencePlotTransform,
    SpectrogramTransform,
)
from qt.features.transform_tier3 import (
    FibonacciLevelTransform,
    PlaceboLevelTransform,
)


class Transform(Protocol):
    name: str

    def fit(self, train: pd.DataFrame) -> Any: ...

    def apply(self, rows: pd.DataFrame, params: Any) -> pd.Series: ...


class Identity:
    name = "identity"

    def fit(self, train: pd.DataFrame) -> None:
        return None

    def apply(self, rows: pd.DataFrame, params: None) -> pd.Series:
        return rows["value"]


def run(t: Transform, rows: pd.DataFrame, train_mask: pd.Series, version: int) -> pd.DataFrame:
    """Fit ``t`` on ``rows[train_mask]`` only, apply it to every row, and return the rows under
    ``feature_version = version``. The new version must differ from every input version."""
    if (rows["feature_version"] == version).any():
        raise ValueError(f"version {version} already exists in the input: pick a new version")
    params = t.fit(rows[train_mask])
    out = rows.copy()
    out["value"] = t.apply(rows, params).to_numpy()
    out["feature_version"] = version
    return out


TRANSFORMS: dict[str, type[Transform]] = {
    Identity.name: Identity,
    QuantileRankGaussTransform.name: QuantileRankGaussTransform,
    PeriodicEncodingTransform.name: PeriodicEncodingTransform,
    MacroAnchorScaleTransform.name: MacroAnchorScaleTransform,
    SoftRegimeNormTransform.name: SoftRegimeNormTransform,
    OhlcChartImageTransform.name: OhlcChartImageTransform,
    GafTransform.name: GafTransform,
    MtfTransform.name: MtfTransform,
    RecurrencePlotTransform.name: RecurrencePlotTransform,
    SpectrogramTransform.name: SpectrogramTransform,
    FibonacciLevelTransform.name: FibonacciLevelTransform,
    PlaceboLevelTransform.name: PlaceboLevelTransform,
}

__all__ = [
    "Transform",
    "Identity",
    "run",
    "TRANSFORMS",
    "QuantileRankGaussTransform",
    "PeriodicEncodingTransform",
    "MacroAnchorScaleTransform",
    "SoftRegimeNormTransform",
    "OhlcChartImageTransform",
    "GafTransform",
    "MtfTransform",
    "RecurrencePlotTransform",
    "SpectrogramTransform",
    "FibonacciLevelTransform",
    "PlaceboLevelTransform",
]
