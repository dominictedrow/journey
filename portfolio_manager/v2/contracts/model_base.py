"""Common base interface for all 21 Portfolio Manager v2 models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from contracts.validators import validate_scores
from contracts.wiring import WIRING_TABLE, ModelSpec, validate_wiring_inputs
from src.lock import enforce_cpu_when_locked, require_data_gate


class BaseV2Model(ABC):
    """Shared contract implemented by every model module in src/models/<id>/."""

    model_id: str

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if self.model_id not in WIRING_TABLE:
            raise ValueError(f"Invalid model_id '{self.model_id}'.")
        self.config: dict[str, Any] = dict(config or {})
        self.spec: ModelSpec = WIRING_TABLE[self.model_id]

    def validate_inputs(
        self,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        *,
        strict_required: bool = False,
    ) -> None:
        validate_wiring_inputs(
            self.model_id,
            score_models=(score_inputs or {}).keys(),
            raw_input_keys=(raw_inputs or {}).keys(),
            strict_required=strict_required,
        )

    def fit(
        self,
        dataset: dict[str, Any],
        *,
        gate_path: Path | None = None,
        device: str = "cpu",
    ) -> dict[str, float]:
        """Train on real data. Strictly blocked by the training lock until Dom signs the gate."""
        require_data_gate(gate_path=gate_path)
        return self._fit_impl(dataset, device=device, smoke=False)

    def fit_smoke(self, dataset: dict[str, Any]) -> dict[str, float]:
        """Tiny CPU-only smoke fit on tests/fake_data/. Never touches GPUs or real data."""
        device = enforce_cpu_when_locked("cpu")
        return self._fit_impl(dataset, device=device, smoke=True)

    @abstractmethod
    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        """Internal training implementation shared by fit() and fit_smoke()."""

    @abstractmethod
    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return a DataFrame conforming strictly to contracts.schemas.SCORES_SCHEMA."""

    @abstractmethod
    def save(self, path: Path | str) -> Path:
        """Persist model weights and preprocessing state to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path | str) -> "BaseV2Model":
        """Reload model identically from disk."""

    def format_scores_df(self, df: pd.DataFrame, *, enforce_oof_gap: bool = True) -> pd.DataFrame:
        validate_scores(df, enforce_oof_gap=enforce_oof_gap)
        return df
