"""Leave-one-covariate-family-out (PREREGISTRATION, "Falsification exhibits").

A family is a group of features that carry one piece of information under several names:
the ``_lead2w`` and ``_lead4w`` copies of one announcement, or every variable a single source
publishes. Dropping one feature of a family while its twin stays in tells you nothing, so
the unit dropped is the family.

:data:`FAMILY_RULES` splits the ACP advisories, which carry four separate kinds of policy
(booking slots, draft limits, lane outages, capacity), into one family each. Every other
feature falls into the family named after its source, e.g. ``gatun`` or ``sca_circulars``.

Conditions, in the order :func:`conditions` gives and :func:`run_ablation` runs them:

- ``full``: every feature.
- ``none``: no covariates at all (``features=None`` to the harness). The exogenous-only
  models then predict the expanding training mean (D-037), which is the floor. A plus-lags
  model still reads its target lags here, so ``none`` is the floor only for the
  exogenous-only pool, which is the default.
- ``drop_<family>``: the feature frame with that family's rows removed before the harness
  sees it, so no model can be handed them.

Each output row's model is renamed ``<model>|<condition>``. ``results.validate_forecasts``
places no constraint on model names, and ``|`` appears in no model, feature or family name,
so the split back is unambiguous.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import pandas as pd

from chokepoint import metrics
from chokepoint import results as rs
from chokepoint.backtest import run_backtest
from chokepoint.features import parse_feature_name
from chokepoint.models import EXOG_ONLY, covariate_pool
from chokepoint.models.design import LEAD_PATTERN, MONTHLY_LEAD_PATTERN

__all__ = [
    "CONDITION_SEPARATOR",
    "EXHIBIT",
    "FAMILY_RULES",
    "ablation_table",
    "conditions",
    "family_of",
    "feature_families",
    "run_ablation",
]

EXHIBIT = "ablation"
CONDITION_SEPARATOR = "|"

#: ``(source, regex on the variable segment with any _leadNw or _leadNm suffix stripped, family)``.
#: Ordered: the first match wins. A feature no rule matches belongs to family ``<source>``.
FAMILY_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("acp_advisories", re.compile(r"^booking_slots_"), "acp.slots"),
    ("acp_advisories", re.compile(r"^draft_"), "acp.draft"),
    ("acp_advisories", re.compile(r"^lane_outage_"), "acp.lane_outage"),
    ("acp_advisories", re.compile(r"^transit_capacity"), "acp.capacity"),
    # Suez (S07, fixed before any Suez covariate result): the three toll levers the SCA
    # announces. Route exemptions are a rebate by another name, so they join the rebates.
    ("sca_circulars", re.compile(r"^dues_change_"), "sca.dues"),
    ("sca_circulars", re.compile(r"^(rebate_|route_rebate|route_exemption)"), "sca.rebates"),
    ("sca_circulars", re.compile(r"^surcharge_"), "sca.surcharges"),
)


def family_of(name: str) -> str:
    """The family of one ``source.geography.variable`` feature name."""
    source, _geography, variable = parse_feature_name(str(name))
    stem = MONTHLY_LEAD_PATTERN.sub("", LEAD_PATTERN.sub("", variable))
    for rule_source, pattern, family in FAMILY_RULES:
        if source == rule_source and pattern.search(stem):
            return family
    return source


def feature_families(names: Iterable[str]) -> dict[str, list[str]]:
    """``{family: sorted feature names}``, families sorted, duplicates collapsed."""
    grouped: dict[str, set[str]] = {}
    for name in names:
        grouped.setdefault(family_of(name), set()).add(str(name))
    return {family: sorted(grouped[family]) for family in sorted(grouped)}


def conditions(
    families: Iterable[str], *, include_full: bool = True, include_none: bool = True
) -> list[str]:
    """The condition labels in run order: ``full``, ``none``, then ``drop_<family>`` sorted."""
    labels: list[str] = []
    if include_full:
        labels.append("full")
    if include_none:
        labels.append("none")
    labels.extend(f"drop_{family}" for family in sorted(set(families)))
    return labels


def _relabel(frame: pd.DataFrame, condition: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["model"] = (frame["model"].astype(str) + CONDITION_SEPARATOR + condition).astype(
        "string"
    )
    return frame


def run_ablation(
    weekly: pd.DataFrame,
    features: pd.DataFrame,
    *,
    names: Sequence[str] = EXOG_ONLY,
    families: Iterable[str] | None = None,
    include_full: bool = True,
    include_none: bool = True,
    **backtest_kwargs: Any,
) -> pd.DataFrame:
    """One ``run_backtest`` per condition, concatenated, models named ``<model>|<condition>``.

    ``families`` picks which families to drop (default: every family in ``features``). A
    family not present in the frame is a ``KeyError``, since dropping it would be a no-op
    that reads as "this family does not matter". ``allow_future_covariates`` in the kwargs
    is honoured and the pool is built to match it.
    """
    if "models" in backtest_kwargs:
        raise TypeError("'models' is set by the ablation itself, from `names`")
    kwargs = dict(backtest_kwargs)
    oracle = bool(kwargs.get("allow_future_covariates", False))
    seed = int(kwargs.get("seed", 0))
    caller_extra = dict(kwargs.pop("extra_config", None) or {})

    present = feature_families(features["feature"].astype(str).unique())
    wanted = sorted(present) if families is None else sorted(set(families))
    unknown = [family for family in wanted if family not in present]
    if unknown:
        raise KeyError(f"families {unknown} are not in this feature frame; have {sorted(present)}")

    runs: list[pd.DataFrame] = []
    for condition in conditions(wanted, include_full=include_full, include_none=include_none):
        if condition == "full":
            frame: pd.DataFrame | None = features
        elif condition == "none":
            frame = None
        else:
            dropped = set(present[condition.removeprefix("drop_")])
            frame = features.loc[~features["feature"].astype(str).isin(dropped)]
            if frame.empty:
                frame = None
        models = covariate_pool(oracle=oracle, names=tuple(names), seed=seed)
        scored = run_backtest(
            weekly,
            models,
            features=frame,
            extra_config={**caller_extra, "exhibit": EXHIBIT, "condition": condition},
            **kwargs,
        )
        runs.append(_relabel(scored, condition))

    if not runs:
        return pd.DataFrame(columns=list(rs.FORECAST_COLUMNS))
    combined = pd.concat(runs, ignore_index=True)
    rs.validate_forecasts(combined)
    return combined


def ablation_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Pooled WAPE (%) per (chokepoint, horizon, model, condition), and ``delta_vs_full``.

    ``delta_vs_full = wape - wape(full)``. Positive means dropping the family made the model
    worse, i.e. the family was helping. ``NaN`` when no ``full`` condition was run. Raises
    ``ValueError`` if a condition scored different origins from ``full``, because then the
    delta compares two different sets of weeks.
    """
    split = forecasts["model"].astype(str).str.rsplit(CONDITION_SEPARATOR, n=1, expand=True)
    if split.shape[1] != 2 or split[1].isna().any():
        raise ValueError(f"every model must be named '<model>{CONDITION_SEPARATOR}<condition>'")
    frame = forecasts.assign(base_model=split[0], condition=split[1])

    rows: list[dict[str, Any]] = []
    cutoffs: dict[tuple, frozenset] = {}
    for (chokepoint, horizon, model, condition), block in frame.groupby(
        ["chokepoint", "horizon", "base_model", "condition"], sort=True
    ):
        cutoffs[(chokepoint, int(horizon), model, condition)] = frozenset(block["cutoff"])
        rows.append(
            {
                "chokepoint": str(chokepoint),
                "horizon": int(horizon),
                "model": str(model),
                "condition": str(condition),
                "n_origins": int(block["cutoff"].nunique()),
                "wape": metrics.wape(
                    block["y_true"].to_numpy(dtype="float64"),
                    block["y_pred"].to_numpy(dtype="float64"),
                ),
            }
        )
    table = pd.DataFrame(
        rows, columns=["chokepoint", "horizon", "model", "condition", "n_origins", "wape"]
    )

    full_wape: dict[tuple, float] = {}
    for key, origins in cutoffs.items():
        chokepoint, horizon, model, condition = key
        full_key = (chokepoint, horizon, model, "full")
        if full_key in cutoffs and origins != cutoffs[full_key]:
            raise ValueError(
                f"{model}|{condition} at {chokepoint} h={horizon} scored different origins "
                "from the full condition"
            )
    for row in rows:
        if row["condition"] == "full":
            full_wape[(row["chokepoint"], row["horizon"], row["model"])] = row["wape"]
    table["delta_vs_full"] = [
        row["wape"] - full_wape.get((row["chokepoint"], row["horizon"], row["model"]), float("nan"))
        for row in rows
    ]
    return table
