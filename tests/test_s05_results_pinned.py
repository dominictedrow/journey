"""``results/s05_panama.json`` is regenerated from the pinned snapshots, not taken on trust.

The S05 headline is a null: every covariate model loses to the trailing 4-week mean (D-040).
That claim lives in a committed JSON file, and until this test existed nothing checked that
the file still matches what the code produces. This re-runs the cheap and the decisive parts
of ``scripts/run_s05.py`` through the script's own loaders, so the protocol is not
re-derived here:

* the naive baselines, giving the bar (mean4) and the superseded bar (mean52), with their
  origin counts;
* ``gbm_exog``, the best exogenous-only model, and its full comparison row against mean4
  (relative improvement, HAC interval, MDE, DM).

``sarimax_*`` and ``gbm_lags`` are left out for runtime. They share the harness and the
design matrix with ``gbm_exog``, so a drift in either shows up here.

Tolerance
---------
The same code on the same snapshots is deterministic: LightGBM runs with
``deterministic=True``, one thread and a fixed seed, and the baselines are closed-form. The
only freedom left is floating-point summation order across library builds, so WAPE is pinned
to 1e-6 percentage points and the relative statistics to 1e-6. A failure is not a tolerance
to widen. It means the snapshot, the feature frame, the harness or a model changed, and the
JSON has to be regenerated with a decision row saying why.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from chokepoint import backtest as bt
from chokepoint import baselines as bl
from chokepoint import fetch
from chokepoint import portwatch as pw
from chokepoint import results as rs
from chokepoint.models import covariate_pool
from chokepoint.stats import tests as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "results" / "s05_panama.json").read_text(encoding="utf-8"))
WAPE_TOL = 1e-6
REL_TOL = 1e-6


def _load_script():
    spec = importlib.util.spec_from_file_location("run_s05", ROOT / "scripts" / "run_s05.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_s05 = _load_script()

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not fetch.snapshot_path(pw.SOURCE, snapshot_date=run_s05.PORTWATCH_SNAPSHOT).is_file(),
        reason=f"no {run_s05.PORTWATCH_SNAPSHOT} PortWatch snapshot",
    ),
    pytest.mark.skipif(
        not run_s05.FEATURE_SNAPSHOT.is_file(),
        reason=f"no feature snapshot at {run_s05.FEATURE_SNAPSHOT}",
    ),
]


def _rows(section: str, model: str) -> dict[int, dict]:
    return {int(r["horizon"]): r for r in RESULTS[section] if r["model"] == model}


@pytest.fixture(scope="module")
def weekly() -> pd.DataFrame:
    return run_s05.weekly_panel()


@pytest.fixture(scope="module")
def features(weekly: pd.DataFrame) -> pd.DataFrame:
    return run_s05.panama_features(weekly)


@pytest.fixture(scope="module")
def forecasts(weekly: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    base = bt.run_backtest(weekly, list(bl.NAIVE_BASELINES), **run_s05._common())
    gbm = bt.run_backtest(
        weekly, covariate_pool(names=("gbm_exog",)), features=features, **run_s05._common(),
        extra_config={"stage": "s05_main"},
    )
    return pd.concat([base, gbm], ignore_index=True)


def test_protocol_matches_what_is_rerun(features: pd.DataFrame) -> None:
    protocol = RESULTS["protocol"]
    assert protocol["snapshot_date"] == str(run_s05.PORTWATCH_SNAPSHOT)
    assert protocol["features"] == sorted(features["feature"].unique())
    # D-040: the bar is mean4 at both horizons, and the script still agrees.
    assert protocol["benchmark"] == {"2": "mean4", "4": "mean4"}
    assert all(rs.benchmark_for(run_s05.PANAMA, h) == "mean4" for h in run_s05.HORIZONS)


@pytest.mark.parametrize("horizon", run_s05.HORIZONS)
def test_the_bar_and_the_superseded_bar(forecasts: pd.DataFrame, horizon: int) -> None:
    headline = _rows("headline", "gbm_exog")[horizon]
    superseded = _rows("vs_mean52_superseded_bar", "gbm_exog")[horizon]
    mean4 = st.compare(forecasts, "gbm_exog", "mean4", run_s05.PANAMA, horizon)
    mean52 = st.compare(forecasts, "gbm_exog", "mean52", run_s05.PANAMA, horizon)
    assert mean4.n_origins == headline["n_origins"]
    assert mean4.wape_bench == pytest.approx(headline["wape_bench"], abs=WAPE_TOL)
    assert mean52.wape_bench == pytest.approx(superseded["wape_bench"], abs=WAPE_TOL)


@pytest.mark.parametrize("horizon", run_s05.HORIZONS)
def test_gbm_exog_headline_row(forecasts: pd.DataFrame, horizon: int) -> None:
    pinned = _rows("headline", "gbm_exog")[horizon]
    row = st.compare(forecasts, "gbm_exog", "mean4", run_s05.PANAMA, horizon)
    assert row.benchmark == pinned["benchmark"] == "mean4"
    assert row.n_origins == pinned["n_origins"]
    assert row.wape_model == pytest.approx(pinned["wape_model"], abs=WAPE_TOL)
    for field in ("rel_improvement", "ci90_low", "ci90_high", "mde80", "dm_stat", "dm_pvalue"):
        assert getattr(row, field) == pytest.approx(pinned[field], abs=REL_TOL), field
    assert row.tost_equivalent == pinned["tost_equivalent"]


@pytest.mark.parametrize("horizon", run_s05.HORIZONS)
def test_the_null_still_holds(forecasts: pd.DataFrame, horizon: int) -> None:
    """The sentence the write-up will carry: the best exogenous model does not beat mean4."""
    row = st.compare(forecasts, "gbm_exog", "mean4", run_s05.PANAMA, horizon)
    assert row.wape_model > row.wape_bench
    assert row.ci90_high < 0.10  # inside the pre-registered equivalence margin on the upside
