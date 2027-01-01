"""Smoke test: the app renders end to end against the saved audit, for every label choice."""

from __future__ import annotations

from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.mark.slow
@pytest.mark.network
def test_app_renders_for_every_stratification_label() -> None:
    from streamlit.testing.v1 import AppTest

    from skin_tone_labels.fairness import TONE_LABELS

    app = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not app.exception, app.exception
    for label in TONE_LABELS:
        app.selectbox[0].set_value(label).run()
        assert not app.exception, (label, app.exception)
        assert app.metric[0].value.startswith(("+", "-"))
    app.sidebar.radio[1].set_value("complete").run()
    app.sidebar.radio[2].set_value("shared").run()
    assert not app.exception, app.exception
