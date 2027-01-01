"""Covariate models for S05. ``design`` is the frozen shared interface (D-037).

:func:`covariate_pool` is the one constructor experiments use, so the oracle, the ablation
and the placebos all run the same four models with the same settings.
"""

from __future__ import annotations

from collections.abc import Sequence

EXOG_ONLY: tuple[str, ...] = ("sarimax_exog", "gbm_exog")
PLUS_LAGS: tuple[str, ...] = ("sarimax_lags", "gbm_lags")  # break the premise (D-001)


def covariate_pool(
    features: Sequence[str] | None = None,
    *,
    oracle: bool = False,
    names: Sequence[str] = EXOG_ONLY + PLUS_LAGS,
    seed: int = 0,
) -> list:
    """Fresh instances of the named covariate models, in reporting order.

    ``oracle`` must equal the run's ``allow_future_covariates``. ``features`` restricts every
    model to those covariates (``None`` = all supplied).
    """
    from chokepoint.models.gbm import LightGBMForecaster
    from chokepoint.models.sarimax import SarimaxExog, SarimaxLags

    build = {
        "sarimax_exog": lambda: SarimaxExog(features=features, oracle=oracle),
        "sarimax_lags": lambda: SarimaxLags(features=features, oracle=oracle),
        "gbm_exog": lambda: LightGBMForecaster(features=features, oracle=oracle, seed=seed),
        "gbm_lags": lambda: LightGBMForecaster(
            lags=True, features=features, oracle=oracle, seed=seed
        ),
    }
    unknown = [name for name in names if name not in build]
    if unknown:
        raise KeyError(f"unknown covariate models {unknown}; known: {sorted(build)}")
    return [build[name]() for name in names]
