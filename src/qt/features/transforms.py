"""Transform hook (component doc 07 §7, D-068 Q19).

A data transform turns feature rows into a NEW feature version: raw tables and existing
versions are never touched. It is fit on a fold's training rows only, then applied to any rows.
Phase 7 ships the hook and the identity transform; Phase 9c runs the transform EXPs.

Rows are long-form: ``asof, asset_id, feature_name, feature_version, value``.
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd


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
