"""The committed sidecar matches what the committed results say, and the figure's claim holds."""

import json
from pathlib import Path

import pytest

from chokepoint import figures

ROOT = Path(__file__).resolve().parents[1]
SIDECAR = ROOT / "docs" / "img" / "panama_vs_suez.json"


def test_sidecar_matches_results():
    # A JSON round trip preserves floats exactly, so plain equality is the right check.
    assert json.loads(SIDECAR.read_text()) == figures.panama_vs_suez_values(ROOT / "results")


def test_sidecar_covers_both_series_every_model_and_horizon():
    rows = json.loads(SIDECAR.read_text())["rows"]
    keys = {(r["series"], r["horizon"], r["model"]) for r in rows}
    assert len(keys) == len(rows) == 2 * 2 * len(figures.PANAMA_VS_SUEZ_MODELS)
    assert {r["benchmark"] for r in rows} == {"mean4"}


def test_title_claim_no_exogenous_model_beats_the_bar_at_either_canal():
    # The suptitle says no exogenous-only model beats the bar. Every point estimate is
    # below zero, and no interval lies wholly above it. It does NOT say every interval
    # excludes an improvement: one does not, and it is pinned here so that the exception
    # stays visible rather than being rounded into the headline.
    rows = json.loads(SIDECAR.read_text())["rows"]
    exog = [r for r in rows if not r["breaks_premise"]]
    assert exog and all(r["rel_improvement_pct"] < 0 for r in exog)
    assert not any(r["ci90_low_pct"] > 0 for r in exog)
    open_upper = {(r["series"], r["horizon"], r["model"]) for r in exog if r["ci90_high_pct"] >= 0}
    assert open_upper == {("Panama", 4, "sarimax_exog")}


def test_plot_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    dest = tmp_path / "f.png"
    figures.plot_panama_vs_suez(figures.panama_vs_suez_values(ROOT / "results"), dest)
    assert dest.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_all_series_values_skip_missing_reports_and_read_the_rest(tmp_path):
    for _label, fname, _h in figures.ALL_SERIES[:2]:
        (tmp_path / fname).write_text((ROOT / "results" / fname).read_text())
    values = figures.all_series_values(tmp_path)
    assert values["series"] == ["Panama", "Suez"]
    assert len(values["rows"]) == 2 * len(figures.ALL_SERIES_MODELS) * 2
    dest = tmp_path / "all.png"
    figures.plot_all_series(values, dest)
    assert dest.read_bytes()[:4] == b"\x89PNG"


def test_committed_all_series_sidecar_matches_results_if_present():
    sidecar = ROOT / "docs" / "img" / "all_series.json"
    if not sidecar.is_file():
        pytest.skip("all_series figure not generated yet")
    assert json.loads(sidecar.read_text()) == figures.all_series_values(ROOT / "results")
