"""The frozen result schemas, the provenance block, and which baseline is the bar.

This module is deliberately the dullest in the project and it is frozen before any model
code is written, because every later session reads it and a schema that moves mid-project
makes two runs incomparable without anyone noticing.

Two tables, not one
-------------------
``docs/PLAN.md`` S02 sketched a single results table carrying ``metric_name`` and
``metric_value`` per ``(run_id, model, chokepoint, fold, cutoff, horizon)``. That shape
does not survive contact with WAPE. WAPE pooled over origins is
``sum |error| / sum |actual|``, which is **not** the mean of per-origin WAPEs, and a
per-fold WAPE on a single observation is just the absolute percentage error — the metric
this project explicitly refuses to headline, since transit counts reach zero during
closures. So the primitive is a **forecast row**, one per scored origin carrying
``y_true`` and ``y_pred``, and metrics are derived from it (D-024). Nothing is lost: the
per-fold table is recoverable from the forecast table, the reverse is not.

:data:`FORECAST_COLUMNS` is what the harness emits, one row per
``(run_id, model, chokepoint, fold, horizon)``. :data:`METRIC_COLUMNS` is what
:func:`score_forecasts` aggregates it into, one row per
``(run_id, model, chokepoint, horizon, regime, metric_name)`` and the thing that becomes
the committed CSV and JSON (D-017).

Provenance
----------
Every row carries ``manifest_hash``, ``git_sha``, ``pkg_versions`` and ``config_hash``, so
a number in the README can be traced to the data it scored, the code that scored it and the
versions it ran under. ``run_id`` is **derived from the configuration, not from the clock**:
two identical runs produce the same ``run_id`` and therefore overwrite rather than
accumulate, which is what makes "is this still the same number?" answerable.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

__all__ = [
    "BENCHMARK",
    "DEFAULT_BENCHMARK",
    "FORECAST_COLUMNS",
    "FORECAST_DTYPES",
    "HORMUZ_HEADLINE_CUTOFF",
    "METRIC_COLUMNS",
    "PANAMA",
    "RESULTS_ROOT",
    "benchmark_for",
    "config_hash",
    "headline_rows",
    "provenance",
    "read_forecasts",
    "run_id_for",
    "score_forecasts",
    "validate_forecasts",
    "write_forecasts",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Per-fold forecasts live here, gitignored (D-017). Aggregates are committed separately.
RESULTS_ROOT = _REPO_ROOT / "results" / "runs"

#: The packages whose versions change a number if they change. Not the whole environment:
#: a full freeze makes every run look different from every other run.
_TRACKED_PACKAGES = ("pandas", "numpy", "scipy", "statsmodels", "lightgbm", "scikit-learn")


# --------------------------------------------------------------------------------------
# The forecast table — the primitive
# --------------------------------------------------------------------------------------

#: One row per scored forecast origin. Frozen; adding a column is a decision row.
FORECAST_DTYPES: dict[str, str] = {
    # Identity
    "run_id": "string",
    "model": "string",
    "chokepoint": "string",
    "fold": "int64",
    "horizon": "int64",
    # What was forecast
    "target": "string",
    "cutoff": "datetime64[ns]",
    "target_week": "datetime64[ns]",
    "step": "int64",
    "y_true": "float64",
    "y_pred": "float64",
    # Fold geometry, so a reader can reconstruct the walk without rerunning it
    "train_start": "datetime64[ns]",
    "train_end": "datetime64[ns]",
    "test_start": "datetime64[ns]",
    "test_end": "datetime64[ns]",
    "gap": "int64",
    "window_type": "string",
    "n_train": "int64",
    "seed": "int64",
    "fit_seconds": "float64",
    # Provenance
    "snapshot_date": "string",
    "config_hash": "string",
    "manifest_hash": "string",
    "git_sha": "string",
    "pkg_versions": "string",
}

FORECAST_COLUMNS: tuple[str, ...] = tuple(FORECAST_DTYPES)


#: One row per aggregated metric. ``n_origins`` is mandatory, not optional: D-016 requires
#: the denominator to travel with the number, because with overlapping 4-week forecasts the
#: effective sample is far smaller than the row count and a metric without its ``n`` invites
#: exactly the misreading the pre-registration exists to prevent.
METRIC_COLUMNS: tuple[str, ...] = (
    "run_id",
    "model",
    "chokepoint",
    "horizon",
    "target",
    "regime",
    "metric_name",
    "metric_value",
    "n_origins",
    "benchmark",
    "window_type",
    "gap",
    "seed",
    "config_hash",
    "manifest_hash",
    "git_sha",
    "pkg_versions",
    "computed_at_utc",
)


# --------------------------------------------------------------------------------------
# Which baseline is the bar (D-023)
# --------------------------------------------------------------------------------------

PANAMA = "chokepoint2"

#: The benchmark every model is scored against, **per series and horizon**.
#:
#: The rule is the strongest naive baseline **on the window being scored** (D-040, decided
#: by Dom, superseding D-023's Panama exception). D-023 named the trailing 52-week mean at
#: Panama because it wins on the ``docs/RESEARCH.md`` §6 window, which ends before
#: 2023-10-01, at 4.8 against 4.9 at h=2 and 4.9 against 5.6 at h=4. That is still true
#: and is pinned in ``tests/test_research_baselines.py``. But the S05 scored window runs
#: through the 2023-24 drought and the 2026 episode. On that window the 52-week mean runs
#: 8.98 / 9.35 WAPE against the 4-week mean's 5.24 / 5.67, so benchmarking on it would let
#: a model "pass" while losing to every persistence baseline. That is the failure D-023
#: itself warned against, in reverse.
#:
#: Keyed by ``(chokepoint, horizon)``; anything absent falls through to
#: :data:`DEFAULT_BENCHMARK`. Empty since D-040. An exception needs a new decision row,
#: checked on the scoring window before any result is read.
BENCHMARK: dict[tuple[str, int], str] = {}

DEFAULT_BENCHMARK = "mean4"

#: Hormuz is out of headline scoring from this date (D-007). GPS jamming corrupts the
#: AIS-derived truth there and the residual error is unquantified, so the series is
#: reported separately rather than dropped from the data.
HORMUZ_HEADLINE_CUTOFF = pd.Timestamp("2026-03-01")
HORMUZ = "chokepoint6"


def benchmark_for(chokepoint: str, horizon: int) -> str:
    """The name of the baseline that is the bar for this series and horizon (D-040).

    ``BENCHMARK`` is empty since D-040, so every series gets :data:`DEFAULT_BENCHMARK`.
    """
    return BENCHMARK.get((chokepoint, int(horizon)), DEFAULT_BENCHMARK)


def headline_rows(frame: pd.DataFrame, *, week_column: str = "target_week") -> pd.DataFrame:
    """Drop the rows that are excluded from headline scoring (D-007).

    Applied at scoring time rather than at load time, so the excluded rows still exist and
    can be reported in their own table. ``chokepoint`` and ``week_column`` must be present.
    """
    for column in ("chokepoint", week_column):
        if column not in frame.columns:
            raise KeyError(f"headline_rows needs a {column!r} column")
    weeks = pd.to_datetime(frame[week_column])
    excluded = (frame["chokepoint"] == HORMUZ) & (weeks >= HORMUZ_HEADLINE_CUTOFF)
    return frame.loc[~excluded].copy()


# --------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------


def _git_sha() -> str:
    """The commit the run was made from, with ``-dirty`` when the tree is not clean.

    A dirty tree is the common case during a session and pretending otherwise would make
    the provenance block a lie, so it is recorded rather than hidden.
    """
    try:
        sha = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"
    try:
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
        )
    except (subprocess.SubprocessError, OSError):
        dirty = False
    return f"{sha}-dirty" if dirty else sha


def _package_versions() -> str:
    from importlib import metadata

    versions: dict[str, str] = {}
    for package in _TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:  # pragma: no cover - env-dependent
            versions[package] = "absent"
    return json.dumps(versions, sort_keys=True)


def _manifest_hash(source: str | None) -> str:
    """The canonical-frame SHA-256 of the data this run scored, from ``data/MANIFEST.json``.

    Read lazily and tolerantly: a unit test on the synthetic fixture has no manifest row,
    and failing the run over that would make the offline modelling path unusable.
    """
    from chokepoint import fetch

    try:
        entries = fetch.read_manifest().get("entries", [])
    except (OSError, json.JSONDecodeError):  # pragma: no cover - corrupt manifest
        return "unknown"
    if source is not None:
        entries = [entry for entry in entries if entry.get("source") == source]
    if not entries:
        return "none"
    newest = max(entries, key=lambda entry: str(entry.get("path", "")))
    return str(newest.get("sha256", "unknown"))


def provenance(*, source: str | None = None) -> dict[str, str]:
    """The block that travels with every result row.

    ``CHOKEPOINT_GIT_SHA`` overrides the git lookup, for CI images that build from a
    tarball with no ``.git`` directory.
    """
    return {
        "manifest_hash": _manifest_hash(source),
        "git_sha": os.environ.get("CHOKEPOINT_GIT_SHA") or _git_sha(),
        "pkg_versions": _package_versions(),
    }


def _canonical_json(config: Mapping[str, Any]) -> str:
    def _default(value: Any) -> Any:
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if hasattr(value, "isoformat"):
            return value.isoformat()
        if isinstance(value, (set, frozenset)):
            return sorted(str(item) for item in value)
        return str(value)

    return json.dumps(config, sort_keys=True, default=_default, separators=(",", ":"))


def config_hash(config: Mapping[str, Any]) -> str:
    """SHA-256 of the canonicalised run configuration, hex, truncated to 16 characters.

    Truncated because it is an identifier in a filename and a table, not a security
    primitive; 64 bits of a SHA-256 does not collide across the runs one project makes.
    """
    return hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest()[:16]


def run_id_for(config: Mapping[str, Any]) -> str:
    """A deterministic run id: the same configuration always names the same run.

    Deliberately not timestamped. A timestamped id makes every rerun a new row and turns
    "did this number move?" into an archaeology problem; a configuration-derived id makes a
    rerun overwrite, so a drift shows up as a changed value rather than a second file.
    """
    return f"run-{config_hash(config)}"


# --------------------------------------------------------------------------------------
# Validation and IO
# --------------------------------------------------------------------------------------


def validate_forecasts(frame: pd.DataFrame) -> None:
    """Fail loudly on anything that would make the rows unscoreable later.

    Called by the harness on its own output, so a schema mistake surfaces at the end of a
    two-minute run rather than at the start of an analysis session.
    """
    missing = [column for column in FORECAST_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"forecast rows are missing columns: {missing}")
    extra = [column for column in frame.columns if column not in FORECAST_DTYPES]
    if extra:
        raise ValueError(f"forecast rows carry unexpected columns: {extra}")

    for column, dtype in FORECAST_DTYPES.items():
        actual = str(frame[column].dtype)
        if actual != dtype:
            raise ValueError(f"column {column!r} has dtype {actual}, expected {dtype}")

    if frame.empty:
        return

    key = ["run_id", "model", "chokepoint", "horizon", "fold"]
    duplicated = frame.duplicated(subset=key)
    if duplicated.any():
        raise ValueError(
            f"{int(duplicated.sum())} duplicate rows on {key} — the same origin was "
            "scored twice, which would double-count it in every metric"
        )

    if frame["y_true"].isna().any():
        raise ValueError("y_true contains NaN; an unobserved week must not be scored")
    if (frame["target_week"] <= frame["cutoff"]).any():
        raise ValueError("a target week is not after its forecast origin")
    if (frame["train_end"] > frame["cutoff"]).any():
        raise ValueError("training data extends past the forecast origin")
    offsets = (frame["target_week"] - frame["cutoff"]).dt.days
    if not (offsets == frame["horizon"] * 7).all():
        raise ValueError("target_week is not cutoff plus horizon weeks on every row")


def write_forecasts(
    frame: pd.DataFrame, *, root: Path | None = None, run_id: str | None = None
) -> Path:
    """Write per-fold forecasts to ``results/runs/<run_id>.parquet`` (gitignored)."""
    validate_forecasts(frame)
    if run_id is None:
        ids = frame["run_id"].unique()
        if len(ids) != 1:
            raise ValueError(f"expected one run_id in the frame, found {len(ids)}")
        run_id = str(ids[0])
    directory = Path(root) if root is not None else RESULTS_ROOT
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}.parquet"
    frame.to_parquet(path, index=False)
    return path


def read_forecasts(path: Path) -> pd.DataFrame:
    """Read forecasts back and re-validate. A stored file is not trusted on sight."""
    frame = pd.read_parquet(path)
    validate_forecasts(frame)
    return frame


# --------------------------------------------------------------------------------------
# Aggregation — the coupling point between the harness and the metric functions
# --------------------------------------------------------------------------------------


def score_forecasts(
    forecasts: pd.DataFrame,
    *,
    train_tails: Mapping[tuple[str, int], Sequence[float]] | None = None,
    regimes: pd.DataFrame | None = None,
    metric_names: Sequence[str] = ("wape", "mase", "rel_mae"),
    headline_only: bool = True,
) -> pd.DataFrame:
    """Aggregate forecast rows into :data:`METRIC_COLUMNS` rows.

    This lives here, and not in ``metrics.py``, on purpose. ``CLAUDE.md`` says the lead owns
    the coupling point between the harness and the metrics, and ``docs/PLAN.md`` gives
    ``metrics.py`` to a builder; the way to honour both is to keep ``metrics.py`` a set of
    pure array functions that know nothing about result rows, and put the frame-shaped
    aggregation on this side of the line (D-024).

    ``train_tails`` supplies the in-sample series MASE needs for its denominator, keyed by
    ``(chokepoint, horizon)``. ``regimes`` is an optional
    ``(chokepoint, week_start, regime)`` frame; without it everything scores as ``all``.
    """
    from chokepoint import metrics

    if forecasts.empty:
        return pd.DataFrame(columns=list(METRIC_COLUMNS))

    frame = headline_rows(forecasts) if headline_only else forecasts.copy()
    frame = frame.assign(regime="all")
    if regimes is not None:
        labelled = frame.merge(
            regimes.rename(columns={"week_start": "target_week", "regime": "_regime"}),
            on=["chokepoint", "target_week"],
            how="left",
        )
        labelled["_regime"] = labelled["_regime"].fillna("baseline")
        frame = pd.concat(
            [frame, labelled.assign(regime=labelled["_regime"]).drop(columns=["_regime"])],
            ignore_index=True,
        )

    computed_at = datetime.now(UTC).isoformat(timespec="seconds")
    rows: list[dict[str, Any]] = []
    group_keys = ["chokepoint", "horizon", "regime"]

    for (chokepoint, horizon, regime), block in frame.groupby(group_keys, sort=True):
        benchmark = benchmark_for(str(chokepoint), int(horizon))
        benchmark_block = block.loc[block["model"] == benchmark]
        benchmark_pred = (
            benchmark_block.set_index("fold")["y_pred"] if not benchmark_block.empty else None
        )
        for model, rows_for_model in block.groupby("model", sort=True):
            ordered = rows_for_model.sort_values("fold")
            y_true = ordered["y_true"].to_numpy(dtype="float64")
            y_pred = ordered["y_pred"].to_numpy(dtype="float64")
            first = ordered.iloc[0]
            for metric_name in metric_names:
                value = _metric_value(
                    metrics,
                    metric_name,
                    y_true=y_true,
                    y_pred=y_pred,
                    train_tail=(train_tails or {}).get((str(chokepoint), int(horizon))),
                    benchmark_pred=(
                        None
                        if benchmark_pred is None
                        else benchmark_pred.reindex(ordered["fold"]).to_numpy(dtype="float64")
                    ),
                )
                rows.append(
                    {
                        "run_id": first["run_id"],
                        "model": model,
                        "chokepoint": chokepoint,
                        "horizon": int(horizon),
                        "target": first["target"],
                        "regime": regime,
                        "metric_name": metric_name,
                        "metric_value": value,
                        "n_origins": len(ordered),
                        "benchmark": benchmark,
                        "window_type": first["window_type"],
                        "gap": int(first["gap"]),
                        "seed": int(first["seed"]),
                        "config_hash": first["config_hash"],
                        "manifest_hash": first["manifest_hash"],
                        "git_sha": first["git_sha"],
                        "pkg_versions": first["pkg_versions"],
                        "computed_at_utc": computed_at,
                    }
                )
    return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))


def _metric_value(
    metrics: Any,
    name: str,
    *,
    y_true: Any,
    y_pred: Any,
    train_tail: Sequence[float] | None,
    benchmark_pred: Any,
) -> float:
    """Dispatch to ``metrics.py``, returning NaN when a metric's inputs are unavailable.

    NaN rather than an exception, because a missing MASE denominator on one regime block
    must not abort the scoring of the other forty.
    """
    import numpy as np

    if name == "wape":
        return float(metrics.wape(y_true, y_pred))
    if name == "mase":
        if train_tail is None or len(train_tail) < 2:
            return float("nan")
        return float(
            metrics.mase(y_true, y_pred, y_train=np.asarray(train_tail, dtype="float64"))
        )
    if name == "rel_mae":
        if benchmark_pred is None or np.isnan(benchmark_pred).any():
            return float("nan")
        return float(metrics.rel_mae(y_true, y_pred, y_pred_benchmark=benchmark_pred))
    raise KeyError(f"unknown metric {name!r}")
