"""The S07b cross-series reading: the four checks, BH over the whole family, the verdict."""

import json
from pathlib import Path

from chokepoint import crossseries as cs

ROOT = Path(__file__).resolve().parents[1]


def _blob(low, p, spa_p=0.01, placebo_p=0.01, oracle_low=-0.2):
    head = [{"model": m, "horizon": h, "benchmark": "mean4", "n_origins": 250,
             "wape_model": 4.0, "wape_bench": 5.0, "rel_improvement": low + 0.05,
             "ci90_low": low, "ci90_high": low + 0.1, "mde80": 0.1, "dm_pvalue": p}
            for m in ("sarimax_exog", "gbm_exog", "gbm_lags") for h in (2, 4)]
    return {"headline": head,
            "spa": [{"horizon": h, "p_consistent": spa_p} for h in (2, 4)],
            "circular_placebo": [{"model": m, "horizon": h, "p_value": placebo_p}
                                 for m in ("sarimax_exog", "gbm_exog") for h in (2, 4)],
            "oracle_vs_bar": [{"model": "gbm_exog:oracle", "horizon": 2,
                               "ci90_low": oracle_low}]}


def test_only_exog_models_are_in_the_family_and_bh_spans_it():
    t = cs.cell_table({"a": _blob(-0.3, 0.5), "b": _blob(-0.3, 0.5)})
    assert len(t) == 2 * 2 * 2 and set(t["model"]) == {"sarimax_exog", "gbm_exog"}
    assert (t["dm_pvalue_bh_family"] >= t["dm_pvalue"]).all()


def test_skill_needs_all_four_checks():
    assert cs.cell_table({"a": _blob(0.15, 0.001)})["skill"].all()
    assert not cs.cell_table({"a": _blob(0.05, 0.001)})["skill"].any()  # inside the margin
    assert not cs.cell_table({"a": _blob(0.15, 0.001, spa_p=0.5)})["skill"].any()
    assert not cs.cell_table({"a": _blob(0.15, 0.001, placebo_p=0.3)})["skill"].any()
    assert not cs.cell_table({"a": _blob(0.15, 0.2)})["skill"].any()


def test_verdict_separates_a_null_with_and_without_a_failing_oracle():
    assert cs.summary({"a": _blob(-0.3, 0.9)})["verdict"].startswith(
        "a null at every series, and the oracle")
    v = cs.summary({"a": _blob(-0.3, 0.9, oracle_low=0.2)})["verdict"]
    assert "does not lose everywhere" in v
    assert cs.summary({"a": _blob(0.15, 0.001)})["series_with_skill"] == ["a"]


def test_the_two_canals_read_as_a_null_under_the_same_rule():
    blobs = {p: json.loads((ROOT / "results" / f).read_text())
             for p, f in (("panama", "s05_panama.json"), ("suez", "s07_suez.json"))}
    out = cs.summary(blobs)
    assert out["n_cells"] == 8 and out["series_with_skill"] == []


def test_a_significantly_worse_model_does_not_survive_bh():
    # Two-sided DM: a tiny p-value with the model behind the bar is not a survivor (D-051).
    t = cs.cell_table({"a": _blob(-0.5, 0.0001)})
    assert (t["rel_improvement"] < 0).all() and not t["survives_bh"].any()
    assert cs.cell_table({"a": _blob(0.15, 0.0001)})["survives_bh"].all()
