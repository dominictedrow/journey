"""Placebo exhibits: the circular-shift covariate placebo and the random-date restriction placebo.

Both exhibits ask the same question of a different object: *is the alignment between the
covariate and the target doing the work, or would any covariate with the same shape do as
well?* A model that forecasts just as well from a covariate slid six months out of place has
not learned anything about that covariate. It has learned its distribution, its seasonality
or the fact that it gives the fit an extra degree of freedom.

Exhibit 1: the circular-shift covariate placebo
-----------------------------------------------
:func:`run_circular_placebo` reruns the rolling-origin backtest with **every** covariate
rolled forward by the same ``k`` weeks, with wraparound, for a handful of random ``k``, and
compares the true alignment's pooled WAPE with the shifted ones (:func:`placebo_summary`).

**Why a circular shift and not a permutation.** Permuting a covariate column i.i.d. destroys
its autocorrelation as well as its alignment. The model is then scored on inputs unlike any it
was trained on. It leaves its training manifold, it degrades for that reason alone, and the
covariate's apparent importance is inflated (Hooker, Mentch & Zhou 2021, "Unrestricted
permutation forces extrapolation"). A weekly covariate here is a lake level, a draft
announcement or a policy step, all heavily autocorrelated. A permutation would turn them into
white noise, and almost any model would then look worse. The circular shift keeps each
covariate's marginal distribution exactly, keeps its autocorrelation except at the single
wraparound seam, and breaks only its alignment with the target. Shifting all covariates by
the same ``k`` also keeps their mutual structure, so the placebo tests the covariate block
against the target and not one covariate against the others.

**Publication offsets travel with the value.** Each row keeps its own
``week_start - available_at`` offset when it moves, so a moved announced-policy row is still
announced its original number of weeks ahead of the week it now describes, and a moved state
row is still published with its original lag. The placebo therefore passes through the same
leakage guard as the real run (D-025). It cannot gain or lose lead time, which would confound
the comparison.

**Shift range.** Shifts are drawn uniformly from ``[min_shift, L - min_shift]``, where ``L``
is the *shortest* covariate grid in the frame. Then ``k < L`` for every covariate, so no
feature is rolled by a multiple of its own length and no draw is a disguised identity. The
default ``min_shift = 26`` keeps every draw at least half a year from the truth in either
direction, so that a covariate that is simply smooth is not credited with alignment it only
nearly has.

**Shifts that the pre-flight refuses.** A sparse covariate (a few announcements clustered in
one year, say) can be rolled so that every one of its rows is published after the last
forecast origin. ``run_backtest`` then refuses it, correctly (D-025). Dropping that feature
from the draw would change the covariate set between the placebo and the truth, and it would
hide the fact. So this module checks reachability itself, with the harness's own
:func:`~chokepoint.backtest.assert_features_usable` on the harness's own fold geometry,
**before** calling the backtest. A refused ``(draw, chokepoint, horizon)`` is kept as a row
with ``wape = NaN`` and the guard's message in ``refused``. :func:`placebo_summary` excludes
those rows from the distribution and reports how many there were in ``n_refused``, so the
p-value is read as conditional on the shift being reachable, and a reader can see how often
that condition bit. A refusal at the **true** alignment is not a placebo outcome. It is a
broken feature frame, and it raises. No ``LeakageError`` from inside the backtest is ever
caught. Only the pre-flight is checked, and only through its public function.

Exhibit 2: the random-date placebo for draft restrictions
---------------------------------------------------------
:func:`random_date_placebo` asks whether Panama transits fall during announced draft
restrictions by more than they fall at random times of year. The restriction indicator
(:func:`restriction_indicator`) is 1 where an announced Neopanamax draft is below 50 ft. 50 ft
is the locks' published design draft, a physical constant, so no data-derived "normal" enters
(D-037). The effect (:func:`effect`) is the mean deviation of the target from its own trailing
52-week mean (ending a week earlier, so the week itself is not in its baseline), in restricted
weeks minus unrestricted weeks.

The null distribution moves each restriction episode, whole and with its length kept, to the
**same week of the year** in a uniformly drawn year of the series, with ±``jitter_weeks`` of
jitter. Season-matching matters because Panama restrictions are dry-season events, and
transits have their own seasonal cycle. A placebo that put episodes in any week of the year
would compare the dry season with the whole year and credit the restrictions with the
seasonal cycle. Only years in which the moved episode fits are drawn. After jitter the start is
clipped so the episode lies inside the series. Moved episodes that overlap are merged, as the
true indicator would merge them.

What a non-significant result does and does not mean
----------------------------------------------------
The real series has only a handful of restriction episodes, mostly the 2023-24 drought. With
``E`` episodes and ``Y`` years the season-matched placebo has at most about ``Y**E`` distinct
placements before jitter. Its resolution is coarse, and its power is low against anything
but a large effect. A large p-value therefore says that **this sample cannot distinguish** the
restriction weeks from same-season weeks in other years. It does **not** say the restrictions
had no effect. Report the effect size and the placebo distribution next to the p-value, not the
p-value alone (D-016). A small p-value says the true dates are unusual among same-season dates.
It does not say the draft caused the drop: a drought lowers the lake, the draft and, through
other channels, the traffic at once. The circular-shift p-value has the same floor issue: with
``n`` draws the smallest achievable p is ``1 / (1 + n)``, so a handful of draws can never be
"significant at 1%", and that is a statement about ``n``, not about the covariates.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from chokepoint import backtest
from chokepoint.metrics import wape
from chokepoint.models import covariate_pool

__all__ = [
    "DESIGN_DRAFT_FT",
    "PLACEBO_COLUMNS",
    "RESTRICTION_FEATURE",
    "circular_shift",
    "draw_shifts",
    "effect",
    "episodes",
    "feature_grid_lengths",
    "placebo_indicators",
    "placebo_summary",
    "random_date_placebo",
    "restriction_indicator",
    "run_circular_placebo",
]

_WEEK = pd.Timedelta(days=7)

#: Published design draft of the Neopanamax locks, in feet. A physical constant (D-037).
DESIGN_DRAFT_FT = 50.0
RESTRICTION_FEATURE = "acp_advisories.panama.draft_neopanamax_ft_lead2w"

#: One row per (draw, shift, chokepoint, horizon, model). ``draw = -1, shift = 0`` is the truth.
PLACEBO_COLUMNS: tuple[str, ...] = (
    "draw", "shift", "chokepoint", "horizon", "model", "wape", "n_origins", "refused",
)


# --------------------------------------------------------------------------------------
# Exhibit 1: circular shift
# --------------------------------------------------------------------------------------


def _grid_positions(weeks: pd.Series, name: str) -> tuple[np.ndarray, int, pd.Timestamp]:
    first = weeks.min()
    delta = (weeks - first).to_numpy()
    steps = delta / np.timedelta64(7, "D")
    positions = np.rint(steps).astype(np.int64)
    if not np.allclose(steps, positions):
        raise ValueError(
            f"{name}: week_start values are not a whole number of weeks apart, so the "
            "feature has no weekly grid to roll along"
        )
    if len(np.unique(positions)) != len(positions):
        raise ValueError(
            f"{name}: duplicate week_start rows. A circular shift needs one value per week"
        )
    return positions, int(positions.max()) + 1, first


def feature_grid_lengths(features: pd.DataFrame) -> dict[str, int]:
    """Each feature's complete weekly grid length, first to last ``week_start`` inclusive."""
    weeks = pd.to_datetime(features["week_start"])
    out: dict[str, int] = {}
    for name, block in weeks.groupby(features["feature"].astype(str)):
        out[str(name)] = round((block.max() - block.min()) / _WEEK) + 1
    return out


def circular_shift(
    features: pd.DataFrame,
    shift_weeks: int,
    *,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Roll each named feature ``shift_weeks`` positions along its own weekly grid, wrapping.

    The grid runs from the feature's first to its last ``week_start``. Missing weeks stay
    missing and roll with the values, so a gap pattern moves intact. Each row keeps its
    publication offset ``week_start - available_at``, so ``available_at`` becomes
    ``new week_start - offset``. Rows keep their positions in the frame and only their
    ``week_start`` and ``available_at`` change, so the schema, dtypes, per-feature row counts
    and value multisets are preserved exactly. A shift of 0, or of a multiple of a feature's
    grid length, returns it unchanged. Features not named pass through untouched.
    """
    missing = [column for column in backtest.FEATURE_COLUMNS if column not in features.columns]
    if missing:
        raise KeyError(f"feature frame is missing columns {missing}")
    out = features.copy()
    if len(out) == 0:
        return out
    shift_weeks = int(shift_weeks)
    names_column = out["feature"].astype(str)
    present = set(names_column.unique())
    if feature_names is None:
        targets = sorted(present)
    else:
        targets = [str(name) for name in feature_names]
        unknown = sorted(set(targets) - present)
        if unknown:
            raise KeyError(f"circular_shift: features not in the frame: {unknown}")

    week_dtype = out["week_start"].dtype
    avail_dtype = out["available_at"].dtype
    weeks_all = pd.to_datetime(out["week_start"])
    avail_all = pd.to_datetime(out["available_at"])
    new_weeks = weeks_all.copy()
    new_avail = avail_all.copy()
    for name in targets:
        mask = (names_column == name).to_numpy()
        weeks = weeks_all.loc[mask]
        positions, length, first = _grid_positions(weeks, name)
        moved = (positions + shift_weeks) % length
        if np.array_equal(moved, positions):
            continue
        offset = weeks - avail_all.loc[mask]
        rolled = first + pd.to_timedelta(moved * 7, unit="D")
        rolled = pd.Series(rolled, index=weeks.index)
        new_weeks.loc[mask] = rolled
        new_avail.loc[mask] = rolled - offset
    out["week_start"] = new_weeks.astype(week_dtype)
    out["available_at"] = new_avail.astype(avail_dtype)
    return out


def draw_shifts(n_weeks: int, n: int, *, min_shift: int = 26, seed: int) -> np.ndarray:
    """``n`` shifts uniform on the integers ``[min_shift, n_weeks - min_shift]``."""
    n_weeks, n, min_shift = int(n_weeks), int(n), int(min_shift)
    if n < 0:
        raise ValueError(f"n must be non-negative, not {n}")
    if min_shift < 1:
        raise ValueError(f"min_shift must be at least 1 week, not {min_shift}")
    if n_weeks - min_shift < min_shift:
        raise ValueError(
            f"min_shift={min_shift} leaves no room on a {n_weeks}-week grid: the range "
            f"[{min_shift}, {n_weeks - min_shift}] is empty"
        )
    rng = np.random.default_rng(seed)
    return rng.integers(min_shift, n_weeks - min_shift, size=n, endpoint=True)


def _fold_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "min_train": kwargs.get("min_train", backtest.MIN_TRAIN_WEEKS),
        "window_type": kwargs.get("window_type", "expanding"),
        "step": kwargs.get("step", 1),
        "first_origin": kwargs.get("first_origin"),
    }


def _weeks_of(weekly: pd.DataFrame, chokepoint: str) -> pd.DatetimeIndex:
    block = weekly.loc[weekly["portid"] == chokepoint, "week_start"]
    return pd.DatetimeIndex(pd.to_datetime(block)).sort_values()


def _refusal(
    weekly: pd.DataFrame, features: pd.DataFrame, chokepoint: str, horizon: int,
    fold_kwargs: dict[str, Any],
) -> str:
    """The pre-flight's message if it refuses this frame for this series, else ``""``."""
    folds = backtest.rolling_origins(
        _weeks_of(weekly, chokepoint), horizon=horizon, **fold_kwargs
    )
    checked = features.assign(available_at=pd.to_datetime(features["available_at"]))
    try:
        backtest.assert_features_usable(checked, folds)
    except backtest.LeakageError as error:
        return str(error)
    return ""


def run_circular_placebo(
    weekly: pd.DataFrame,
    features: pd.DataFrame,
    *,
    n_shifts: int,
    names: Sequence[str] = ("sarimax_exog",),
    min_shift: int = 26,
    seed: int = 0,
    shifts: Sequence[int] | None = None,
    **backtest_kwargs: Any,
) -> pd.DataFrame:
    """The true alignment plus ``n_shifts`` circular-shift placebos, pooled WAPE per cell.

    Each draw shifts **all** covariates by the same ``k`` (see the module docstring for the
    range) and reruns :func:`chokepoint.backtest.run_backtest` with fresh
    ``covariate_pool(names=names)`` models. ``shifts`` overrides the random draws, for
    tests and for rerunning a specific shift. ``backtest_kwargs`` go to ``run_backtest``
    unchanged, apart from ``chokepoints`` and ``horizons``, which this function loops over
    itself so a pre-flight refusal is confined to the one (chokepoint, horizon) it affects.

    Returns :data:`PLACEBO_COLUMNS`. The truth is ``draw = -1, shift = 0``. A draw the
    pre-flight refuses has ``wape = NaN`` and the refusal message in ``refused``.
    """
    for forbidden in ("models", "features", "allow_future_covariates"):
        if forbidden in backtest_kwargs:
            raise TypeError(f"run_circular_placebo sets {forbidden!r} itself")
    kwargs = dict(backtest_kwargs)
    chokepoints = kwargs.pop("chokepoints", None)
    if chokepoints is None:
        chokepoints = sorted(weekly["portid"].astype(str).unique())
    horizons = [int(h) for h in kwargs.pop("horizons", (2, 4))]
    user_extra = dict(kwargs.pop("extra_config", None) or {})
    fold_kwargs = _fold_kwargs(kwargs)

    if shifts is None:
        grid = min(feature_grid_lengths(features).values())
        drawn = draw_shifts(grid, n_shifts, min_shift=min_shift, seed=seed)
    else:
        drawn = np.asarray([int(k) for k in shifts], dtype=np.int64)
    plan = [(-1, 0)] + [(index, int(k)) for index, k in enumerate(drawn)]

    rows: list[dict[str, Any]] = []
    for draw, shift in plan:
        frame = features if shift == 0 else circular_shift(features, shift)
        for chokepoint in chokepoints:
            for horizon in horizons:
                refused = _refusal(weekly, frame, chokepoint, horizon, fold_kwargs)
                if refused:
                    if draw == -1:
                        raise backtest.LeakageError(
                            "the unshifted feature frame is refused by the pre-flight, so "
                            f"there is no true alignment to compare against: {refused}"
                        )
                    for model in names:
                        rows.append(
                            {"draw": draw, "shift": shift, "chokepoint": chokepoint,
                             "horizon": horizon, "model": model, "wape": np.nan,
                             "n_origins": 0, "refused": refused}
                        )
                    continue
                forecasts = backtest.run_backtest(
                    weekly,
                    covariate_pool(names=names),
                    chokepoints=[chokepoint],
                    horizons=[horizon],
                    features=frame,
                    extra_config={
                        **user_extra,
                        "placebo": "circular_shift",
                        "placebo_draw": draw,
                        "placebo_shift": shift,
                    },
                    **kwargs,
                )
                for model, block in forecasts.groupby("model", sort=False):
                    rows.append(
                        {"draw": draw, "shift": shift, "chokepoint": chokepoint,
                         "horizon": horizon, "model": str(model),
                         "wape": float(wape(block["y_true"], block["y_pred"])),
                         "n_origins": len(block), "refused": ""}
                    )
    out = pd.DataFrame(rows, columns=list(PLACEBO_COLUMNS))
    return out.astype(
        {"draw": "int64", "shift": "int64", "horizon": "int64", "wape": "float64",
         "n_origins": "int64", "chokepoint": "string", "model": "string", "refused": "string"}
    )


def placebo_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per (chokepoint, horizon, model): true WAPE, placebo mean and 5th percentile, rank p.

    ``p_value = (1 + #{placebo wape <= true wape}) / (1 + n)``, one-sided: small means the
    true alignment beats the shifted ones. Its floor is ``1 / (1 + n)``. Refused draws are
    excluded from ``n`` and counted in ``n_refused``. ``n_distinct_shifts`` counts the
    distinct shift values among the scored draws (audit c3): shifts are drawn with
    replacement, so ``n`` overstates the independent placebos, and a repeated shift is the
    same forecast scored twice.
    """
    keys = ["chokepoint", "horizon", "model"]
    out: list[dict[str, Any]] = []
    for key, block in frame.groupby(keys, sort=True):
        truth = block.loc[block["draw"] == -1, "wape"]
        if len(truth) != 1:
            raise ValueError(f"{key}: expected exactly one true-alignment row, found {len(truth)}")
        true_wape = float(truth.iloc[0])
        placebo = block.loc[block["draw"] != -1]
        refused = placebo["wape"].isna()
        values = placebo.loc[~refused, "wape"].to_numpy(dtype="float64")
        n = len(values)
        out.append(
            {
                "chokepoint": key[0], "horizon": int(key[1]), "model": key[2],
                "true_wape": true_wape,
                "placebo_mean": float(values.mean()) if n else np.nan,
                "placebo_p05": float(np.percentile(values, 5)) if n else np.nan,
                "p_value": (1 + int((values <= true_wape).sum())) / (1 + n),
                "n_placebo": n,
                "n_distinct_shifts": int(placebo.loc[~refused, "shift"].nunique()),
                "n_refused": int(refused.sum()),
            }
        )
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# Exhibit 2: random-date placebo for draft restrictions
# --------------------------------------------------------------------------------------


def restriction_indicator(
    features: pd.DataFrame,
    *,
    feature: str = RESTRICTION_FEATURE,
    design_draft_ft: float = DESIGN_DRAFT_FT,
    weeks: pd.DatetimeIndex | None = None,
) -> pd.Series:
    """Weekly 0/1, 1 where an announced draft is below the design draft.

    Indexed by ``week_start`` over ``weeks`` if given, else over the feature's own grid from
    first to last row. Weeks with no announcement are 0: nothing announced is no restriction.
    If two rows share a week (they should not), the lower draft counts.
    """
    block = features.loc[features["feature"].astype(str) == feature]
    if block.empty and weeks is None:
        raise KeyError(f"{feature!r} has no rows and no weeks were given")
    per_week = (
        block.assign(week_start=pd.to_datetime(block["week_start"]))
        .groupby("week_start")["value"].min()
    )
    if weeks is None:
        weeks = pd.date_range(per_week.index.min(), per_week.index.max(), freq="7D")
    weeks = pd.DatetimeIndex(weeks)
    flag = (per_week < float(design_draft_ft)).astype("int64")
    out = flag.reindex(weeks, fill_value=0).astype("int64")
    out.index.name = "week_start"
    out.name = "restricted"
    return out


def episodes(indicator: pd.Series) -> list[tuple[pd.Timestamp, int]]:
    """Contiguous runs of 1, as ``(first week, length in weeks)``, in order."""
    values = np.asarray(indicator, dtype="int64") != 0
    padded = np.concatenate([[False], values, [False]]).astype(np.int8)
    change = np.diff(padded)
    starts = np.flatnonzero(change == 1)
    ends = np.flatnonzero(change == -1)
    index = indicator.index
    return [(index[start], int(end - start)) for start, end in zip(starts, ends, strict=True)]


def _deviation(y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    y = y.astype("float64")
    baseline = y.rolling(52, min_periods=52).mean().shift(1)
    dev = (y - baseline).to_numpy()
    valid = np.isfinite(dev)
    return np.where(valid, dev, 0.0), valid


def _effects(dev: np.ndarray, valid: np.ndarray, masks: np.ndarray) -> np.ndarray:
    masks = masks.astype(bool)
    inside = masks & valid
    outside = ~masks & valid
    n_in = inside.sum(axis=1)
    n_out = outside.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_in = (inside * dev).sum(axis=1) / n_in
        mean_out = (outside * dev).sum(axis=1) / n_out
    result = mean_in - mean_out
    result[(n_in == 0) | (n_out == 0)] = np.nan
    return result


def effect(y: pd.Series, indicator: pd.Series) -> float:
    """Mean deviation from the trailing 52-week mean, restricted minus unrestricted weeks.

    The trailing mean ends one week before the week it is compared with. Weeks without a full
    52-week history are excluded. ``indicator`` is aligned to ``y``'s index, with 0 where it
    has no entry.
    """
    y = y.sort_index()
    aligned = indicator.reindex(y.index, fill_value=0).to_numpy() != 0
    dev, valid = _deviation(y)
    return float(_effects(dev, valid, aligned[None, :])[0])


def _season_starts(index: pd.DatetimeIndex, start: pd.Timestamp, length: int) -> np.ndarray:
    """Positions of ``start``'s week of year in each year of the series where the episode fits."""
    n = len(index)
    first = index[0]
    candidates = []
    for year in range(index[0].year - 1, index[-1].year + 2):
        try:
            moved = start.replace(year=year)
        except ValueError:  # 29 February
            moved = start.replace(year=year, day=28)
        position = round((moved - first) / _WEEK)
        if 0 <= position <= n - length:
            candidates.append(position)
    return np.unique(np.asarray(candidates, dtype=np.int64))


def placebo_indicators(
    index: pd.DatetimeIndex,
    true_episodes: Sequence[tuple[pd.Timestamp, int]],
    *,
    n_draws: int,
    seed: int = 0,
    jitter_weeks: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Season-matched placebo placements: a ``(n_draws, n_weeks)`` 0/1 mask and the starts.

    Each episode keeps its length, is moved to its own week of year in a uniformly drawn year
    in which it fits, is jittered uniformly by ``±jitter_weeks`` and is clipped to lie inside
    the series. Starts are positions in ``index``, shape ``(n_draws, n_episodes)``.
    """
    index = pd.DatetimeIndex(index)
    n = len(index)
    rng = np.random.default_rng(seed)
    n_ep = len(true_episodes)
    starts = np.zeros((n_draws, n_ep), dtype=np.int64)
    diff = np.zeros((n_draws, n + 1), dtype=np.int64)
    rows = np.arange(n_draws)
    for column, (start, length) in enumerate(true_episodes):
        length = int(length)
        if length > n:
            raise ValueError(f"an episode of {length} weeks does not fit in {n} weeks")
        choices = _season_starts(index, pd.Timestamp(start), length)
        if len(choices) == 0:
            choices = np.asarray([int(index.get_indexer([pd.Timestamp(start)])[0])])
        base = choices[rng.integers(0, len(choices), size=n_draws)]
        jitter = rng.integers(-int(jitter_weeks), int(jitter_weeks), size=n_draws, endpoint=True)
        placed = np.clip(base + jitter, 0, n - length)
        starts[:, column] = placed
        np.add.at(diff, (rows, placed), 1)
        np.add.at(diff, (rows, placed + length), -1)
    masks = (np.cumsum(diff[:, :n], axis=1) > 0).astype(np.int8)
    return masks, starts


def random_date_placebo(
    y: pd.Series,
    indicator: pd.Series,
    *,
    n_draws: int = 1000,
    seed: int = 0,
    jitter_weeks: int = 6,
) -> dict[str, Any]:
    """Where the true restriction effect sits among season-matched random placements.

    ``p_value`` is the two-sided rank ``(1 + #{|placebo| >= |true|}) / (1 + n)``, with
    ``n`` the number of draws whose effect is defined. Pure numpy, no backtest.
    """
    y = y.sort_index()
    aligned = indicator.reindex(y.index, fill_value=0).astype("int64")
    true_episodes = episodes(aligned)
    dev, valid = _deviation(y)
    true_effect = float(_effects(dev, valid, (aligned.to_numpy() != 0)[None, :])[0])
    masks, _ = placebo_indicators(
        y.index, true_episodes, n_draws=n_draws, seed=seed, jitter_weeks=jitter_weeks
    )
    placebo = _effects(dev, valid, masks)
    defined = placebo[np.isfinite(placebo)]
    if np.isfinite(true_effect):
        p_value = (1 + int((np.abs(defined) >= abs(true_effect)).sum())) / (1 + len(defined))
    else:
        p_value = float("nan")
    return {
        "true_effect": true_effect,
        "placebo_effects": placebo,
        "p_value": float(p_value),
        "n_draws": int(n_draws),
        "n_episodes": len(true_episodes),
    }
