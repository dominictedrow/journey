"""panel: each series gets its own place's covariates, and nothing else. Synthetic, fast."""

from __future__ import annotations

import pandas as pd
import pytest

from chokepoint import panel


def _weekly(n=260):
    weeks = pd.date_range("2019-01-06", periods=n, freq="7D")
    return pd.DataFrame({"portid": "chokepoint1", "week_start": weeks, "n_total": 50.0})


def _features(weeks):
    rows = []
    for name, lead in (("sca_circulars.suez.surcharge_pct_lng_lead2w", 2),
                       ("acp_advisories.panama.booking_slots_total_lead2w", 2),
                       ("gatun.gatun_lake.level_ft", 0)):
        for w in weeks:
            rows.append((w, name, 1.0, w - pd.Timedelta(days=7 * lead) if lead else w))
    return pd.DataFrame(rows, columns=["week_start", "feature", "value", "available_at"])


def test_suez_gets_sca_only_and_panama_never_gets_sca():
    weekly = _weekly()
    frame = _features(weekly["week_start"])
    kept, _ = panel.series_features(frame, weekly, "chokepoint1")
    assert set(kept["feature"]) == {"sca_circulars.suez.surcharge_pct_lng_lead2w"}
    kept, _ = panel.series_features(frame, weekly.assign(portid="chokepoint2"), "chokepoint2")
    assert not any(str(n).startswith("sca_circulars.") for n in kept["feature"].unique())
    assert len(kept["feature"].unique()) == 2


def test_a_series_without_a_covariate_set_is_refused_not_run_on_nothing():
    weekly = _weekly().assign(portid="chokepoint5")
    with pytest.raises(panel.PanelError, match="no covariate set"):
        panel.series_features(_features(weekly["week_start"]), weekly, "chokepoint5")
    only_panama = _features(weekly["week_start"])
    only_panama = only_panama.loc[~only_panama["feature"].str.startswith("sca_")]
    with pytest.raises(panel.PanelError, match="holds nothing"):
        panel.series_features(only_panama, _weekly(), "chokepoint1")
