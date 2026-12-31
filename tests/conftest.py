"""Shared fixtures for the S03 source modules, written and frozen by the session lead.

Six builders writing six test files would otherwise each invent a weekly panel, a Sunday
helper and a way of checking that their frame survives the harness — six different ways,
five of which would be subtly wrong about the week anchor.

The fixture that matters is :func:`harness_smoke`. A fetcher whose own unit tests pass can
still emit a frame the backtester refuses, and the backtester is the only judge that
counts, so **every source module's offline test wires its frame through it**:

    def test_to_features_survives_the_harness(recorded_payload, harness_smoke):
        harness_smoke(gatun.SOURCE.to_features(recorded_payload))
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from chokepoint import backtest, calendar, features

FIXTURE_DIR = Path(__file__).parent / "fixtures"
PAYLOAD_DIR = FIXTURE_DIR / "payloads"


@pytest.fixture
def fixture_dir() -> Path:
    """``tests/fixtures``. Small, synthetic, committed."""
    return FIXTURE_DIR


@pytest.fixture
def payload_dir() -> Path:
    """``tests/fixtures/payloads/<source>/`` — a few rows of each source's real shape.

    A recorded payload is the raw response **trimmed to a handful of rows**, kept so that
    ``to_features`` can be tested with no network. It is not third-party data in any
    meaningful sense at that size, but keep it small and keep it to the shape: the point is
    the schema, the preamble lines and the field names, not the values (D-008).
    """
    return PAYLOAD_DIR


@pytest.fixture
def sunday_weeks() -> Callable[[str, int], pd.DatetimeIndex]:
    """``sunday_weeks("2024-01-07", 10)`` -> ten consecutive Sunday-start weeks."""

    def build(start: str, periods: int) -> pd.DatetimeIndex:
        first = pd.Timestamp(start)
        if first.day_of_week != calendar.WEEK_START_SUNDAY:
            raise AssertionError(
                f"{start} is a {first.day_name()}; this project's weeks start on Sunday "
                "(D-022). Pick the Sunday on or before the date you meant."
            )
        return pd.date_range(first, periods=periods, freq="7D")

    return build


@pytest.fixture
def weekly_panel(sunday_weeks) -> pd.DataFrame:
    """A 120-week Panama panel: enough history for a 52-week train and a few origins."""
    weeks = sunday_weeks("2022-01-02", 120)
    return pd.DataFrame(
        {
            "portid": "chokepoint2",
            "week_start": weeks,
            "n_total": [30.0 + (index % 5) - (index % 11) * 0.3 for index in range(len(weeks))],
        }
    )


@pytest.fixture
def harness_smoke(weekly_panel: pd.DataFrame) -> Callable[..., pd.DataFrame]:
    """Run a feature frame through the real harness and assert a model actually saw it.

    Checks three things a source module cannot check about itself:

    1.  :func:`chokepoint.features.validate_features` accepts the frame.
    2.  ``backtest.assert_features_usable`` does not refuse it — i.e. at least one of its
        features is reachable at some origin in the run. A frame keyed on its reference
        period instead of its publication date fails here, which is the point (D-025).
    3.  A model is handed non-empty ``X`` at a real origin. Without this, a source can pass
        every other check and still contribute nothing, and the results table looks the
        same either way.

    ``overlap_weeks`` is how far the fixture panel is shifted so that it covers the same
    weeks the source's own test data does — pass the first week your frame describes.
    """

    def run(
        frame: pd.DataFrame,
        *,
        horizon: int = 2,
        min_train: int = 52,
        step: int = 20,
        require_rows_seen: bool = True,
    ) -> pd.DataFrame:
        validated = features.validate_features(frame)
        if validated.empty:
            raise AssertionError("harness_smoke was handed an empty feature frame")

        # Line the target panel up with whatever weeks the source actually covers, so a
        # fetcher tested on 2019 data and one tested on 2026 data both get real origins.
        first_week = validated["week_start"].min()
        weeks = pd.date_range(first_week, periods=len(weekly_panel), freq="7D")
        panel = weekly_panel.assign(week_start=weeks)

        class SeesFeatures:
            name = "harness_smoke"

            def __init__(self) -> None:
                self.widths: list[int] = []

            def forecast(self, y, horizon, *, X=None, X_future=None):
                self.widths.append(0 if X is None else len(X))
                return float(y.iloc[-1])

        model = SeesFeatures()
        scored = backtest.run_backtest(
            panel,
            [model],
            chokepoints=["chokepoint2"],
            horizons=[horizon],
            min_train=min_train,
            step=step,
            features=validated,
        )
        assert len(scored) > 0, "no origins were scored; the panel and the features missed"
        if require_rows_seen:
            assert any(width > 0 for width in model.widths), (
                "the harness accepted this frame but handed the model no rows at any "
                "origin. Every value is published too late to be usable, which is the "
                "signature of a covariate keyed on its reference period (D-006)."
            )
        return scored

    return run
