"""The oracle and leave-one-family-out exhibits, on a synthetic panel with a known driver.

No network and no real data. The panel is built so the right answer is known in advance:
the target is driven by one announced-policy feature, everything else is noise, and one
state feature equals the future target but is published too late to be used honestly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chokepoint.experiments import ablation, oracle

N_WEEKS = 220
PANAMA = "chokepoint2"
RUN = {"chokepoints": [PANAMA], "horizons": [2], "min_train": 120, "step": 4}

SLOTS2 = "acp_advisories.panama.booking_slots_total_lead2w"
SLOTS4 = "acp_advisories.panama.booking_slots_total_lead4w"
DRAFT = "acp_advisories.panama.draft_max_ft_lead2w"
LEVEL = "gatun.gatun_lake.level_ft"
LATE_TRUTH = "gatun.gatun_lake.rainfall_mm"

_DAY = pd.Timedelta(days=1)


def _rows(weeks: pd.DatetimeIndex, name: str, values, delay_days: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "week_start": weeks,
            "feature": name,
            "value": np.asarray(values, dtype="float64"),
            "available_at": weeks + delay_days * _DAY,
        }
    )


@pytest.fixture
def weeks(sunday_weeks) -> pd.DatetimeIndex:
    return sunday_weeks("2020-01-05", N_WEEKS)


@pytest.fixture
def driven(weeks):
    """Target = 10 + 0.8 * booking slots + small noise. Slots are announced 2 weeks ahead."""
    rng = np.random.default_rng(7)
    slots = rng.integers(20, 40, size=N_WEEKS).astype(float)
    y = 10.0 + 0.8 * slots + rng.normal(0.0, 0.3, size=N_WEEKS)
    weekly = pd.DataFrame({"portid": PANAMA, "week_start": weeks, "n_total": y})
    features = pd.concat(
        [
            _rows(weeks, SLOTS2, slots, -14),
            _rows(weeks, SLOTS4, slots, -28),
            _rows(weeks, DRAFT, rng.normal(48.0, 1.0, size=N_WEEKS), -14),
            _rows(weeks, LEVEL, rng.normal(85.0, 1.0, size=N_WEEKS), 3),
        ],
        ignore_index=True,
    )
    return weekly, features


@pytest.fixture
def late_truth(weeks):
    """A noise target and a state feature equal to it, published ten weeks late."""
    rng = np.random.default_rng(11)
    y = 30.0 + rng.normal(0.0, 3.0, size=N_WEEKS)
    weekly = pd.DataFrame({"portid": PANAMA, "week_start": weeks, "n_total": y})
    return weekly, _rows(weeks, LATE_TRUTH, y, 70)


# --------------------------------------------------------------------------------------
# 1-2. The oracle
# --------------------------------------------------------------------------------------


def test_the_oracle_is_labelled_shares_origins_and_beats_the_real_run_on_late_truth(
    late_truth,
):
    weekly, features = late_truth
    names = ("sarimax_exog", "gbm_exog")
    real = oracle.run_real(weekly, features, names=names, **RUN)
    perfect = oracle.run_oracle(weekly, features, names=names, **RUN)

    assert perfect["model"].str.endswith(":oracle").all()
    assert not real["model"].str.endswith(":oracle").any()
    key = ["chokepoint", "horizon", "cutoff"]
    assert set(map(tuple, real[key].to_numpy())) == set(map(tuple, perfect[key].to_numpy()))
    # One switch only: the config hashes differ (the oracle flag), the origins do not.
    assert set(real["config_hash"]) != set(perfect["config_hash"])

    gap = oracle.oracle_gap(real, perfect)
    assert sorted(gap["model"]) == sorted(names)
    for row in gap.itertuples():
        # The real run only sees the value from 12 weeks back, which is noise; the oracle
        # sees the target itself. It must win by a wide margin, not a rounding error.
        assert row.wape_oracle < 0.5 * row.wape_real, row
        assert row.wape_gap == pytest.approx(row.wape_real - row.wape_oracle)
        assert row.n_origins == real.loc[real["model"] == row.model, "cutoff"].nunique()


def test_oracle_gap_refuses_runs_with_different_origins(late_truth):
    weekly, features = late_truth
    names = ("sarimax_exog",)
    real = oracle.run_real(weekly, features, names=names, **RUN)
    perfect = oracle.run_oracle(weekly, features, names=names, **RUN)

    short = perfect.loc[perfect["cutoff"] != perfect["cutoff"].max()]
    with pytest.raises(ValueError, match="origins"):
        oracle.oracle_gap(real, short)
    with pytest.raises(ValueError, match="oracle"):
        oracle.oracle_gap(perfect, perfect)  # oracle rows passed as the real run
    other = oracle.run_real(weekly, features, names=names, **{**RUN, "step": 5})
    with pytest.raises(ValueError):
        oracle.oracle_gap(other, perfect)


def test_the_oracle_records_itself_and_owns_the_switch(late_truth):
    weekly, features = late_truth
    with pytest.raises(TypeError, match="allow_future_covariates"):
        oracle.run_oracle(
            weekly, features, names=("sarimax_exog",), allow_future_covariates=False, **RUN
        )
    with pytest.raises(ValueError, match="exhibit"):
        oracle.run_oracle(
            weekly, features, names=("sarimax_exog",), extra_config={"exhibit": "x"}, **RUN
        )


# --------------------------------------------------------------------------------------
# 3. Families
# --------------------------------------------------------------------------------------


def test_feature_families_group_leads_together_and_fall_back_to_the_source():
    names = [LEVEL, DRAFT, SLOTS4, SLOTS2, SLOTS2]
    families = ablation.feature_families(names)
    assert families == {
        "acp.draft": [DRAFT],
        "acp.slots": [SLOTS2, SLOTS4],
        "gatun": [LEVEL],
    }
    assert ablation.feature_families(reversed(names)) == families
    assert list(families) == sorted(families)
    assert ablation.family_of("acp_advisories.panama.lane_outage_days_lead4w") == (
        "acp.lane_outage"
    )
    assert ablation.family_of("acp_advisories.panama.transit_capacity") == "acp.capacity"
    assert ablation.family_of("acp_advisories.panama.other_thing") == "acp_advisories"
    # Rules are per source: a draft variable elsewhere is not an ACP draft restriction.
    assert ablation.family_of("sca_circulars.suez.draft_max_ft") == "sca_circulars"


# --------------------------------------------------------------------------------------
# 4-5. The ablation
# --------------------------------------------------------------------------------------


def test_dropping_the_driver_hurts_and_dropping_noise_does_not(driven):
    weekly, features = driven
    forecasts = ablation.run_ablation(weekly, features, **RUN)
    table = ablation.ablation_table(forecasts)

    expected = {"full", "none", "drop_acp.slots", "drop_acp.draft", "drop_gatun"}
    assert set(table["condition"]) == expected
    assert forecasts["model"].str.contains(r"\|", regex=True).all()

    for model, block in table.groupby("model"):
        by = block.set_index("condition")
        full = by.loc["full", "wape"]
        slots_delta = by.loc["drop_acp.slots", "delta_vs_full"]
        assert by.loc["full", "delta_vs_full"] == 0.0
        assert slots_delta > 3.0, (model, by)  # several WAPE points
        assert abs(by.loc["drop_gatun", "delta_vs_full"]) < 0.2 * slots_delta, (model, by)
        assert abs(by.loc["drop_acp.draft", "delta_vs_full"]) < 0.2 * slots_delta, (model, by)
        assert by.loc["none", "wape"] > full + 3.0, (model, by)


def test_the_ablation_never_hands_a_model_a_dropped_family(driven, monkeypatch):
    weekly, features = driven
    created: list[Spy] = []

    class Spy:
        def __init__(self, name: str) -> None:
            self.name = name
            self.seen: set[str] = set()
            self.calls = 0

        def forecast(self, y, horizon, *, X=None, X_future=None):
            self.calls += 1
            for part in (X, X_future):
                if part is not None:
                    self.seen.update(part["feature"].astype(str))
            return float(y.mean())

    def spy_pool(features=None, *, oracle=False, names=(), seed=0):
        assert oracle is False
        spies = [Spy(name) for name in names]
        created.extend(spies)
        return spies

    monkeypatch.setattr(ablation, "covariate_pool", spy_pool)
    names = ("sarimax_exog", "gbm_exog")
    forecasts = ablation.run_ablation(weekly, features, names=names, **RUN)

    families = ablation.feature_families(features["feature"].unique())
    order = ablation.conditions(families)
    assert len(created) == len(order) * len(names)
    everything = set(features["feature"])
    for index, condition in enumerate(order):
        for spy in created[index * len(names) : (index + 1) * len(names)]:
            assert spy.calls > 0
            if condition == "full":
                assert spy.seen == everything
            elif condition == "none":
                assert spy.seen == set()
            else:
                dropped = set(families[condition.removeprefix("drop_")])
                assert spy.seen == everything - dropped, (condition, spy.seen)
    # Each condition is its own run with its own config, so run ids do not collide.
    assert forecasts.groupby("run_id")["model"].nunique().eq(len(names)).all()
    assert forecasts["run_id"].nunique() == len(order)


def test_ablation_refuses_a_family_that_is_not_there(driven):
    weekly, features = driven
    with pytest.raises(KeyError, match="acp.capacity"):
        ablation.run_ablation(weekly, features, families=["acp.capacity"], **RUN)


def test_sca_features_split_into_the_three_toll_levers():
    """Fixed before any Suez covariate result (S07): dues, rebates, surcharges."""
    fam = ablation.family_of
    assert fam("sca_circulars.suez.dues_change_pct_container_lead2w") == "sca.dues"
    assert fam("sca_circulars.suez.rebate_pct_container_130k_lead4w") == "sca.rebates"
    assert fam("sca_circulars.suez.route_rebates_active_lng_lead2w") == "sca.rebates"
    assert fam("sca_circulars.suez.route_exemption_pct_container_lead4w") == "sca.rebates"
    assert fam("sca_circulars.suez.surcharge_pct_crude_tanker_laden_lead2w") == "sca.surcharges"
    # A monthly lead suffix is stripped the same way a weekly one is (D-043).
    assert fam("sca_circulars.suez.surcharge_pct_lng_lead3m") == "sca.surcharges"
