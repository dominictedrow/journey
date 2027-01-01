"""The perfect-foresight covariate oracle (PREREGISTRATION, "Falsification exhibits").

What it does
------------
:func:`run_oracle` runs the covariate pool with ``allow_future_covariates=True``. The harness
then hands each model the **realised** covariate rows for the weeks between the origin and
the target week, whenever they were published, and renames every model ``<name>:oracle``
(D-025). :func:`run_real` makes the same call with the switch off: same models, same origins,
same feature frame, same ``extra_config``. The switch changes the *design*, not only the
rows: the oracle design nests the real one, keeping every real column unchanged and adding
``<state>__realised`` columns and the ``_leadNw`` features too short for the horizon
(D-041, ``models/design.py``). Before D-041 it replaced the as-of state values instead, and
was not an upper bound. :func:`oracle_gap` puts the pooled WAPEs side by side.

What it shows
-------------
An **upper bound on the covariate signal these models can extract**. If a model handed the
future values of its covariates still cannot beat the trailing mean, no amount of better
forecasting of those covariates will rescue it, and a null on the real run is a statement
about the covariates and not about the modelling.

What it does not show
---------------------
- It is a bound for *these* models (``covariate_pool``: OLS, LightGBM and their plus-lags
  variants with fixed settings), not for every possible model. A flexible enough model
  could extract more from the same inputs.
- It is not a forecast. Its numbers are never a result and never go in a headline table;
  the ``:oracle`` suffix exists so they cannot be read as one.
- For announced-policy features it is not the realised schedule. The frame holds only what
  was announced. Under the oracle every ``_leadNw`` column is usable at every horizon, so
  the shortest-lead announced value, the nearest thing the frame holds to what actually
  happened, is added beside the real run's columns (``models/design.py``). A restriction announced and then cancelled still shows
  as announced.
- It can still **lose to a trailing mean**. That is not a bug but the informative case: it
  says the covariate family carries less signal about the target week than the target's
  own recent level does, even with perfect knowledge of the covariate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from chokepoint import metrics
from chokepoint.backtest import run_backtest
from chokepoint.models import EXOG_ONLY, PLUS_LAGS, covariate_pool

__all__ = ["EXHIBIT", "ORACLE_SUFFIX", "oracle_gap", "run_oracle", "run_real"]

EXHIBIT = "oracle"
ORACLE_SUFFIX = ":oracle"
_KEY = ["chokepoint", "horizon", "cutoff"]


def _extra_config(caller: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = dict(caller or {})
    exhibit = merged.get("exhibit", EXHIBIT)
    if exhibit != EXHIBIT:
        raise ValueError(
            f"extra_config['exhibit'] is {exhibit!r}; the oracle exhibit records itself as "
            f"{EXHIBIT!r}, so the two runs it compares can be found by that label"
        )
    return {"exhibit": EXHIBIT, **merged}


def _run(
    weekly: pd.DataFrame,
    features: pd.DataFrame | None,
    *,
    oracle: bool,
    names: Sequence[str],
    backtest_kwargs: dict[str, Any],
) -> pd.DataFrame:
    for reserved in ("allow_future_covariates", "models"):
        if reserved in backtest_kwargs:
            raise TypeError(
                f"{reserved!r} is set by the oracle exhibit itself; passing it would let the "
                "real and oracle runs differ in more than the one switch"
            )
    kwargs = dict(backtest_kwargs)
    extra = _extra_config(kwargs.pop("extra_config", None))
    models = covariate_pool(oracle=oracle, names=tuple(names), seed=int(kwargs.get("seed", 0)))
    return run_backtest(
        weekly,
        models,
        features=features,
        allow_future_covariates=oracle,
        extra_config=extra,
        **kwargs,
    )


def run_oracle(
    weekly: pd.DataFrame,
    features: pd.DataFrame | None,
    *,
    names: Sequence[str] = EXOG_ONLY + PLUS_LAGS,
    **backtest_kwargs: Any,
) -> pd.DataFrame:
    """The covariate pool with perfect foresight of its covariates. Rows named ``*:oracle``."""
    return _run(weekly, features, oracle=True, names=names, backtest_kwargs=backtest_kwargs)


def run_real(
    weekly: pd.DataFrame,
    features: pd.DataFrame | None,
    *,
    names: Sequence[str] = EXOG_ONLY + PLUS_LAGS,
    **backtest_kwargs: Any,
) -> pd.DataFrame:
    """The identical call with the oracle switch off: the arm the oracle is compared to."""
    return _run(weekly, features, oracle=False, names=names, backtest_kwargs=backtest_kwargs)


def _pooled_wape(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for (chokepoint, horizon, model), block in frame.groupby(
        ["chokepoint", "horizon", "base_model"], sort=True
    ):
        rows.append(
            {
                "chokepoint": str(chokepoint),
                "horizon": int(horizon),
                "model": str(model),
                "n_origins": int(block["cutoff"].nunique()),
                column: metrics.wape(
                    block["y_true"].to_numpy(dtype="float64"),
                    block["y_pred"].to_numpy(dtype="float64"),
                ),
            }
        )
    return pd.DataFrame(rows)


def _origin_sets(frame: pd.DataFrame) -> dict[str, set[tuple]]:
    return {
        str(model): set(map(tuple, block[_KEY].itertuples(index=False, name=None)))
        for model, block in frame.groupby("base_model", sort=True)
    }


def oracle_gap(real: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    """Pooled WAPE (%) of the real and oracle runs per (chokepoint, horizon, base model).

    ``wape_gap = wape_real - wape_oracle``: positive means perfect foresight of the
    covariates helped, by that many WAPE points. Models are matched by stripping
    ``:oracle``. Raises ``ValueError`` unless both runs scored the same models on exactly the
    same ``(chokepoint, horizon, cutoff)`` origins, since a pooled WAPE over different
    origins compares two different questions.
    """
    real_models = real["model"].astype(str)
    oracle_models = oracle["model"].astype(str)
    if real_models.str.endswith(ORACLE_SUFFIX).any():
        raise ValueError("the real run contains oracle rows; pass them as `oracle`")
    if not oracle_models.str.endswith(ORACLE_SUFFIX).all():
        raise ValueError("the oracle run contains rows not named '*:oracle'")

    real = real.assign(base_model=real_models)
    oracle = oracle.assign(base_model=oracle_models.str.removesuffix(ORACLE_SUFFIX))

    real_keys = set(map(tuple, real[_KEY].itertuples(index=False, name=None)))
    oracle_keys = set(map(tuple, oracle[_KEY].itertuples(index=False, name=None)))
    if real_keys != oracle_keys:
        raise ValueError(
            f"the runs do not share (chokepoint, horizon, cutoff) origins: "
            f"{len(real_keys - oracle_keys)} only in real, "
            f"{len(oracle_keys - real_keys)} only in oracle"
        )
    real_sets, oracle_sets = _origin_sets(real), _origin_sets(oracle)
    if set(real_sets) != set(oracle_sets):
        raise ValueError(
            f"the runs scored different models: real {sorted(real_sets)}, "
            f"oracle {sorted(oracle_sets)}"
        )
    for model, keys in real_sets.items():
        if keys != oracle_sets[model]:
            raise ValueError(f"{model}: the real and oracle runs scored different origins")

    table = _pooled_wape(real, "wape_real").merge(
        _pooled_wape(oracle, "wape_oracle").drop(columns="n_origins"),
        on=["chokepoint", "horizon", "model"],
        how="inner",
        validate="one_to_one",
    )
    table["wape_gap"] = table["wape_real"] - table["wape_oracle"]
    return table.sort_values(["chokepoint", "horizon", "model"]).reset_index(drop=True)
