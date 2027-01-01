"""LightGBM on the D-037 design, in the exogenous-only and plus-lags variants.

The hyperparameters are fixed here and are **not tuned** (D-009). They are deliberately
small for a training set of 150-400 weekly rows: shallow trees, a slow learning rate and a
minimum leaf size that stops a tree from isolating a single drought week. The model refits
from scratch at every origin (D-026).

"Pooled" in PREREGISTRATION means one model across series. The harness hands a forecaster
one series, so S05, which is Panama-only, fits per series. Pooling across chokepoints is an
S07 interface change for the lead, recorded in the S05 handoff.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from chokepoint.models import design as dz

PARAMS: dict[str, object] = {
    "objective": "regression",
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 7,
    "min_child_samples": 10,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 1,
    "verbose": -1,
}


@dataclass
class LightGBMForecaster:
    """``gbm_exog`` by default; ``lags=True`` gives ``gbm_lags``, which breaks the premise.

    With no usable covariate at an origin, the exogenous-only variant returns the training
    mean. That is what a tree with nothing to split on predicts, and D-037 says so.
    """

    lags: bool = False
    features: Sequence[str] | None = None
    oracle: bool = False
    seed: int = 0
    name: str = ""
    params: dict[str, object] = field(default_factory=lambda: dict(PARAMS))

    def __post_init__(self) -> None:
        if not self.name:
            self.name = "gbm_lags" if self.lags else "gbm_exog"

    def forecast(
        self,
        y: pd.Series,
        horizon: int,
        *,
        X: pd.DataFrame | None = None,
        X_future: pd.DataFrame | None = None,
    ) -> float:
        from lightgbm import LGBMRegressor

        design = dz.drop_constant(
            dz.design_matrix(
                y, horizon, X=X, X_future=X_future, features=self.features,
                lags=self.lags, oracle=self.oracle,
            )
        )
        if not design.columns:
            return float(design.target.mean())
        model = LGBMRegressor(random_state=self.seed, **self.params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(design.train, design.target.to_numpy())
            prediction = model.predict(design.predict.iloc[[-1]])
        value = float(np.asarray(prediction)[0])
        if not np.isfinite(value):
            raise RuntimeError(f"{self.name}: non-finite forecast at h={horizon}")
        return value
