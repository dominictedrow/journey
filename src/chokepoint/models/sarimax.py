"""SARIMAX with exogenous regressors, in the two variants D-037 defines.

``sarimax_exog`` is SARIMAX(0,0,0) with a constant, i.e. ordinary least squares on the
covariates. It is computed by least squares, which gives the same point forecast as the
MLE fit at a small fraction of the cost. It is the only SARIMAX that reads no lagged target.

``sarimax_lags`` is the baseline pool's SARIMA(1,0,1)+c with the covariates as regressors:
a regression with ARMA errors, so it reads lagged targets through its errors and belongs to
the variant that breaks the premise (D-001). Order fixed, not searched, as in ``baselines``.

Both use the ``__present`` encoding for "nothing announced" (D-037). Columns constant over
the training rows are dropped at each origin, since their coefficient cannot be identified.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from chokepoint.baselines import FitFailure
from chokepoint.models import design as dz


def _encoded(y, horizon, X, X_future, features, oracle) -> dz.Design:
    raw = dz.design_matrix(y, horizon, X=X, X_future=X_future, features=features, oracle=oracle)
    return dz.drop_constant(dz.with_presence(raw))


@dataclass
class SarimaxExog:
    features: Sequence[str] | None = None
    oracle: bool = False
    name: str = "sarimax_exog"

    def forecast(self, y, horizon, *, X=None, X_future=None) -> float:
        design = _encoded(y, horizon, X, X_future, self.features, self.oracle)
        target = design.target.to_numpy(dtype="float64")
        if not design.columns:
            return float(target.mean())
        A = np.column_stack([np.ones(len(design.train)), dz.as_array(design.train)])
        coef, *_ = np.linalg.lstsq(A, target, rcond=None)
        row = np.concatenate([[1.0], dz.as_array(design.predict.iloc[[-1]])[0]])
        value = float(row @ coef)
        if not np.isfinite(value):
            raise FitFailure(f"{self.name}: non-finite forecast at h={horizon}")
        return value


@dataclass
class SarimaxLags:
    features: Sequence[str] | None = None
    oracle: bool = False
    order: tuple[int, int, int] = (1, 0, 1)
    name: str = "sarimax_lags"

    def forecast(self, y, horizon, *, X=None, X_future=None) -> float:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        design = _encoded(y, horizon, X, X_future, self.features, self.oracle)
        endog = design.target.to_numpy(dtype="float64")
        exog = dz.as_array(design.train) if design.columns else None
        future = dz.as_array(design.predict) if design.columns else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fitted = SARIMAX(endog, exog=exog, order=self.order, trend="c").fit(disp=False)
                path = np.asarray(fitted.forecast(horizon, exog=future), dtype="float64")
            except Exception as error:  # same contract as baselines.SARIMA
                raise FitFailure(
                    f"{self.name}: SARIMAX{self.order} with {len(design.columns)} regressors "
                    f"failed on {len(endog)} weeks ({type(error).__name__}: {error})"
                ) from error
        value = float(path[-1])
        if not np.isfinite(value):
            raise FitFailure(f"{self.name}: non-finite forecast at h={horizon}")
        return value


